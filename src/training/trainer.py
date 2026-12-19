"""
trainer.py - train one model (split x fold x seed).

AdamW, linear warm-up and cosine decay, cross-entropy with label smoothing, bfloat16 autocast, balanced sampling, and an
exponential moving average of the weights, which is the model that is kept. Test data are never used during training.

The complete state is saved after every epoch, so running the same command again continues a stopped run with the next
epoch. Written to outputs/runs/<split>/fold<k>_seed<s>/:
  model.pt          final averaged weights
  predictions.npz   slice_id, logits, features, fc_w, fc_b for ALL slices; the split file tells which slices are test
  result.json       settings, training history and slice accuracy on val / cal / test
"""
import copy
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from src.config import RECIPE
from src.data.augment import augment
from src.data.dataset import BalancedSampler, SliceData
from src.paths import run_dir
from src.training.model import Classifier, predict
from src.utils.progress import epoch_line
from src.utils.seed import set_seed


def _save(obj, path, writer):
    """Write to a temporary file first, so that a crash never leaves a broken file."""
    tmp = path.with_name("tmp_" + path.name)
    writer(obj, tmp)
    os.replace(tmp, path)


def _schedule(warmup, total):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min((step - warmup) / max(total - warmup, 1), 1.0)))
    return f


@torch.no_grad()
def _update_ema(ema, model, d):
    pairs = list(zip(ema.state_dict().values(), model.state_dict().values()))
    fl = [(a, b) for a, b in pairs if a.is_floating_point()]
    torch._foreach_lerp_([a for a, _ in fl], [b for _, b in fl], 1 - d)
    for a, b in pairs:
        if not a.is_floating_point():
            a.copy_(b)


def _rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def _set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    torch.cuda.set_rng_state_all(s["cuda"])


def is_done(split: str, fold: int, seed: int) -> bool:
    return (run_dir(split, fold, seed) / "result.json").exists()


def train(data: SliceData, fold: int, seed: int, recipe: dict = RECIPE, roles=None) -> dict:
    """Optional recipe keys (defaults = the recipe of the study, src/config.py): backbone ("resnet50"), augment
    ("strong" | "base"), mixup (alpha of the Beta distribution, 0 = off), ema_decay (0 = no weight averaging),
    select ("last" = final weights | "best" = early stopping on the val macro-F1 with patience `patience`, 10).
    roles: None = predictions for every slice (all steps of the study); otherwise only for the slices with these roles
    (the model selection uses ("val", "cal"): it never computes test predictions)."""
    out, R, name = run_dir(data.split, fold, seed), recipe, f"{data.split} fold {fold} seed {seed}"
    out.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    idx = {r: data.indices(fold, r) for r in ("train", "val", "cal", "test")}
    use_ema, level, mix = R.get("ema_decay", 0) > 0, R.get("augment", "strong"), R.get("mixup", 0.0)
    best_mode, patience = R.get("select", "last") == "best", R.get("patience", 10)
    model = Classifier(n_classes=getattr(data, "n_classes", 3), dropout=R["dropout"], name=R.get("backbone", "resnet50"))
    model = model.cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    groups = [{"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": R["weight_decay"]},
              {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=R["lr"])
    sampler = BalancedSampler(idx["train"], data.labels, data.pid, seed)
    mix_rng = np.random.default_rng([20261207, fold, seed]) if mix > 0 else None
    steps = sampler.steps(R["batch_size"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _schedule(R["warmup_epochs"] * steps, R["epochs"] * steps))
    first, history, ckpt = 1, [], out / "checkpoint.pt"
    best = {"f1": -1.0, "loss": np.inf, "epoch": 0, "wait": 0}
    if ckpt.exists():
        c = torch.load(ckpt, map_location="cpu", weights_only=False)       # written by this script
        if c["recipe"] != R:
            raise SystemExit(f"{ckpt} was made with another recipe: delete it to start again")
        for obj, key in ((model, "model"), (ema, "ema"), (opt, "optimizer"), (sched, "scheduler")):
            obj.load_state_dict(c[key])
        sampler.rng.bit_generator.state, first, history = c["sampler"], c["epoch"] + 1, c["history"]
        if mix_rng is not None:
            mix_rng.bit_generator.state = c["mixup"]
        best = c.get("best", best)
        _set_rng_state(c["rng"])
        print(f"    {name}: continues after epoch {c['epoch']}", flush=True)

    t0 = time.time()
    for ep in range(first, R["epochs"] + 1):
        if best_mode and best["wait"] >= patience:
            break
        model.train()
        total = n = 0
        for i, b in enumerate(sampler.epoch(R["batch_size"])):
            x, y = data.batch(b)
            x = augment(x, level)
            if mix_rng is not None:
                lam = float(mix_rng.beta(mix, mix))
                perm = torch.as_tensor(mix_rng.permutation(len(b)), device=data.device)
                x, y2 = lam * x + (1 - lam) * x[perm], y[perm]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x.contiguous(memory_format=torch.channels_last))
            loss = F.cross_entropy(logits.float(), y, label_smoothing=R["label_smoothing"])
            if mix_rng is not None:
                loss = lam * loss + (1 - lam) * F.cross_entropy(logits.float(), y2, label_smoothing=R["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            t = (ep - 1) * steps + i
            if use_ema:
                _update_ema(ema, model, min(R["ema_decay"], (1 + t) / (10 + t)))
            total, n = total + loss.item() * len(b), n + len(b)
        net = ema if use_ema else model                                # the network that is evaluated and kept
        lg = predict(net, data.image[torch.as_tensor(idx["val"], device=data.device)])[0]
        yv = data.labels[idx["val"]]
        history.append({"epoch": ep, "train_loss": total / n, "val_acc": float((lg.argmax(1) == yv).mean())})
        if best_mode:
            f1 = float(f1_score(yv, lg.argmax(1), average="macro"))
            vloss = float(F.cross_entropy(torch.from_numpy(lg), torch.from_numpy(yv).long()).item())
            if f1 > best["f1"] or (f1 == best["f1"] and vloss < best["loss"]):
                best = {"f1": f1, "loss": vloss, "epoch": ep, "wait": 0}
                _save(net.state_dict(), out / "best.pt", torch.save)
            else:
                best["wait"] += 1
            history[-1].update(val_macro_f1=f1, val_loss=vloss)
        _save({"epoch": ep, "recipe": R, "model": model.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
               "scheduler": sched.state_dict(), "sampler": sampler.rng.bit_generator.state, "rng": _rng_state(), "history": history,
               "best": best, **({"mixup": mix_rng.bit_generator.state} if mix_rng is not None else {})}, ckpt, torch.save)
        epoch_line(name, ep, R["epochs"], t0, first)

    net = ema if use_ema else model
    if best_mode:
        net.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))
    _save(net.state_dict(), out / "model.pt", torch.save)
    if roles is None:
        lg, ft = predict(net, data.image)
        roles = ("val", "cal", "test")
    else:
        keep = np.concatenate([idx[r] for r in roles])
        lg = np.zeros((len(data.slice_id), net.head.fc.out_features), np.float32)
        ft = np.zeros((len(data.slice_id), net.head.fc.in_features), np.float16)
        lg[keep], ft[keep] = predict(net, data.image[torch.as_tensor(keep, device=data.device)])
    _save({"slice_id": data.slice_id.astype(np.int32), "logits": lg, "features": ft, "fc_w": net.head.fc.weight.float().cpu().numpy(),
           "fc_b": net.head.fc.bias.float().cpu().numpy()}, out / "predictions.npz", lambda o, f: np.savez_compressed(f, **o))
    res = {"split": data.split, "fold": fold, "seed": seed, "recipe": R, "history": history,
           **({"best_epoch": best["epoch"]} if best_mode else {}),
           "slice_accuracy": {r: float((lg[idx[r]].argmax(1) == data.labels[idx[r]]).mean()) for r in roles}}
    _save(json.dumps(res, indent=1), out / "result.json", lambda o, f: f.write_text(o, encoding="utf-8"))
    ckpt.unlink(missing_ok=True)
    (out / "best.pt").unlink(missing_ok=True)
    return res
