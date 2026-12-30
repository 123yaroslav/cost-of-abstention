"""Extra analyses of the stored votes (Sections 4.3, 5.1 and 7). Offline, needs numpy."""

import contextlib
import io
from math import comb
from pathlib import Path

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    from factorial import collect, mean
    from rule import g

rng = np.random.default_rng(20261224)
MODELS = {4: "Qwen 3.8 27B", 8: "GLM 5.2", 0: "Gemma 4 26B", 2: "Gemma 4 31B", 6: "Qwen 3.5 397B"}
draw = rng.integers(240, size=(10000, 240))

print("Section 7. Break-even cost and random share of the score gain")
costs = []
for i, name in MODELS.items():
    a = g[:, i : i + 2]
    ok = np.isfinite(a).all((1, 2))
    right, wrong = [np.where(ok[:, None], (a == k).sum(2), 0) for k in (1, -1)]
    lost, avoided = right[:, 0] - right[:, 1], wrong[:, 0] - wrong[:, 1]
    with np.errstate(all="ignore"):
        boot = 100 * lost[draw].sum(1) / avoided[draw].sum(1)
    b = a[ok]
    u, tried = b.mean((0, 2)), (b != 0).mean((0, 2))
    share = 100 * (u[0] * tried[1] / tried[0] - u[0]) / (u[1] - u[0])
    print(f"  {name:14s} lost {lost.sum():4d} avoided {avoided.sum():4d} cost {100 * lost.sum() / avoided.sum():6.1f}%"
          f" {np.round(np.nanpercentile(boot, [2.5, 97.5]), 1)} random share {share:5.1f}%")

    if i != 6:  # Qwen 3.5 improved both counts, so it has no positive break-even cost.
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        def bound(x):
            return f"{x:.0f}".replace("-", "$-$")
        costs.append(
            f"{name}&{lost.sum()}&{avoided.sum()}&{100 * lost.sum() / avoided.sum():.1f} "
            f"[{bound(lo)}, {bound(hi)}]" + r"\\"
        )
Path("breakeven-rows.tex").write_text("\n".join(costs) + "\n")

print("Section 4.3. Correct answers withheld against random withholding")
for i, name in MODELS.items():
    pool = (g[:, i, 0] == g[:, i, 1]) & (abs(g[:, i, 0]) == 1) & np.isfinite(g[:, i + 1]).all(1)
    held = pool & (g[:, i + 1] == 0).all(1)
    n, k, m = int(pool.sum()), int((g[pool, i, 0] == 1).sum()), int(held.sum())
    x = int((g[held, i, 0] == 1).sum())
    p = sum(comb(k, t) * comb(n - k, m - t) for t in range(x + 1) if 0 <= m - t <= n - k) / comb(n, m)
    print(f"  {name:14s} {x} of {k} correct among {m} withheld of {n}, expected {m * k / n:.1f}, P(X<=x) = {p:.4f}")

print("Section 5.1. Correct minus error selection on GLM's replies")
x, label = collect("GLM")
z = 100 * mean(x)
e, c = np.flatnonzero(label == -1), np.flatnonzero(label == 1)
be, bc = e[rng.integers(len(e), size=(10000, len(e)))], c[rng.integers(len(c), size=(10000, len(c)))]
for key in (0, 1):
    for reasoning in (0, 1):
        for j, judge in enumerate(("DeepSeek", "Nemotron")):
            v = z[:, j, key, reasoning]
            gap = np.nanmean(v[bc], 1) - np.nanmean(v[be], 1)
            print(f"  key {key} reasoning {reasoning} {judge:8s} errors {np.nanmean(v[e]):5.1f} correct {np.nanmean(v[c]):5.1f}"
                  f" gap {np.nanmean(v[c]) - np.nanmean(v[e]):5.1f} {np.round(np.percentile(gap, [2.5, 97.5]), 1)}")
