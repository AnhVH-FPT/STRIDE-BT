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


def train(data: SliceData, fold: int, seed: int, recipe: dict = RECIPE) -> dict:
    out, R, name = run_dir(data.split, fold, seed), recipe, f"{data.split} fold {fold} seed {seed}"
    out.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    idx = {r: data.indices(fold, r) for r in ("train", "val", "cal", "test")}
    model = Classifier(dropout=R["dropout"]).cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    groups = [{"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": R["weight_decay"]},
              {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=R["lr"])
    sampler = BalancedSampler(idx["train"], data.labels, data.pid, seed)
    steps = sampler.steps(R["batch_size"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _schedule(R["warmup_epochs"] * steps, R["epochs"] * steps))
    first, history, ckpt = 1, [], out / "checkpoint.pt"
    if ckpt.exists():
        c = torch.load(ckpt, map_location="cpu", weights_only=False)       # written by this script
        if c["recipe"] != R:
            raise SystemExit(f"{ckpt} was made with another recipe: delete it to start again")
        for obj, key in ((model, "model"), (ema, "ema"), (opt, "optimizer"), (sched, "scheduler")):
            obj.load_state_dict(c[key])
        sampler.rng.bit_generator.state, first, history = c["sampler"], c["epoch"] + 1, c["history"]
        _set_rng_state(c["rng"])
        print(f"    {name}: continues after epoch {c['epoch']}", flush=True)

    t0 = time.time()
    for ep in range(first, R["epochs"] + 1):
        model.train()
        total = n = 0
        for i, b in enumerate(sampler.epoch(R["batch_size"])):
            x, y = data.batch(b)
            x = augment(x)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x.contiguous(memory_format=torch.channels_last))
            loss = F.cross_entropy(logits.float(), y, label_smoothing=R["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            t = (ep - 1) * steps + i
            _update_ema(ema, model, min(R["ema_decay"], (1 + t) / (10 + t)))
            total, n = total + loss.item() * len(b), n + len(b)
        lg = predict(ema, data.image[torch.as_tensor(idx["val"], device=data.device)])[0]
        history.append({"epoch": ep, "train_loss": total / n, "val_acc": float((lg.argmax(1) == data.labels[idx["val"]]).mean())})
        _save({"epoch": ep, "recipe": R, "model": model.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
               "scheduler": sched.state_dict(), "sampler": sampler.rng.bit_generator.state, "rng": _rng_state(), "history": history},
              ckpt, torch.save)
        epoch_line(name, ep, R["epochs"], t0, first)

    _save(ema.state_dict(), out / "model.pt", torch.save)
    lg, ft = predict(ema, data.image)
    _save({"slice_id": data.slice_id.astype(np.int32), "logits": lg, "features": ft, "fc_w": ema.head.fc.weight.float().cpu().numpy(),
           "fc_b": ema.head.fc.bias.float().cpu().numpy()}, out / "predictions.npz", lambda o, f: np.savez_compressed(f, **o))
    res = {"split": data.split, "fold": fold, "seed": seed, "recipe": R, "history": history,
           "slice_accuracy": {r: float((lg[idx[r]].argmax(1) == data.labels[idx[r]]).mean()) for r in ("val", "cal", "test")}}
    _save(json.dumps(res, indent=1), out / "result.json", lambda o, f: f.write_text(o, encoding="utf-8"))
    ckpt.unlink(missing_ok=True)
    return res
