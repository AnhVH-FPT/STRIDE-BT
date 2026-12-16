"""progress.py - progress lines with percentage, elapsed time and ETA. One new line per update, so logs stay readable."""
import time


def fmt(sec: float) -> str:
    m = sec / 60
    if m < 1:
        return f"{sec:.0f}s"
    return f"{m:.1f}m" if m < 60 else f"{int(m // 60)}h{int(m % 60):02d}m"


def bar(done: int, total: int, width: int = 20) -> str:
    k = int(round(width * done / max(total, 1)))
    return "[" + "#" * k + "." * (width - k) + "]"


class Progress:
    """p = Progress(total, already_done); p.step("label") after each unit of work. The ETA ignores work done earlier."""

    def __init__(self, total: int, already_done: int = 0):
        self.total, self.done, self.new, self.t0 = total, already_done, 0, time.time()

    def step(self, label: str = ""):
        self.done, self.new = self.done + 1, self.new + 1
        el = time.time() - self.t0
        print(f"{bar(self.done, self.total)} {self.done}/{self.total} ({100 * self.done / max(self.total, 1):.1f}%) | {label}"
              f" | elapsed {fmt(el)} | ETA {fmt(el / self.new * (self.total - self.done))}", flush=True)


def epoch_line(label: str, epoch: int, n_epochs: int, t_start: float, first: int, every: int = 10):
    if epoch % every and epoch != n_epochs:
        return
    el = time.time() - t_start
    print(f"    {bar(epoch, n_epochs)} epoch {epoch}/{n_epochs} | {label} | elapsed {fmt(el)}"
          f" | ETA {fmt(el / (epoch - first + 1) * (n_epochs - epoch))}", flush=True)
