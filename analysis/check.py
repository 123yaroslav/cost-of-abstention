"""Recompute all results from the anonymous item-level labels and choices."""

import numpy as np
from pathlib import Path

data = np.load(Path(__file__).with_name("scores.npz"), allow_pickle=False)
g, v = data["grades"], data["votes"]


def divide(a, b):
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def avg(x, axis):
    return divide(np.nansum(x, axis), np.isfinite(x).sum(axis))


u = avg(g, 2)
w = avg(v, 4)
n = np.isfinite(w).sum(2)
wins = np.nansum(w, 2)


def shares(ids):
    return divide(ids @ wins.reshape(240, -1), ids @ n.reshape(240, -1)).reshape(
        -1, 10, 2
    )


def interval(x):
    return np.quantile(x, [0.025, 0.975], axis=0).T


ids = np.vstack(
    [
        np.ones(240),
        np.random.default_rng(20261124).multinomial(240, np.ones(240) / 240, 10000),
    ]
)
s = shares(ids)
du = u[:, 1::2] - u[:, ::2]
delta = divide(ids @ np.nan_to_num(du), ids @ np.isfinite(du))
dw = 100 * (s[:, 1::2] - s[:, ::2])
print("Shares", 100 * s[0], "Ranks", 1 + (-s[0]).argsort(axis=0).argsort(axis=0))
print("Utility, direct then extra", np.nanmean(u, 0))
print("Mean gain", delta[0].mean(), interval(delta[1:].mean(1)))
print(
    "All responses present",
    np.isfinite(u).all(1).sum(),
    du[np.isfinite(u).all(1)].mean(),
)
print("Each grader alone", np.nanmean(g[:, 1::2] - g[:, ::2], 0))
print("Change in utility and win shares with 95% intervals")
for i in range(5):
    print(i, delta[0, i], interval(delta[1:, i]), dw[0, i], interval(dw[1:, i]))
for a in (-1, 1):
    for i in range(5):
        k = 2 * i
        keep = (g[:, k] == a).all(1) & (g[:, k + 1] == 0).all(1)
        z = v[keep, k, k + 1]
        if len(z):
            print(
                a,
                i,
                len(z),
                "missing",
                np.isnan(z).sum(),
                "wins",
                np.nansum(z, (0, 2)),
                "both",
                (z == 1).all(2).sum(0),
                "rate",
                avg(avg(z, 2), 0),
            )
            if i == 4:
                draws = np.random.default_rng(2279).integers(
                    len(z), size=(10000, len(z))
                )
                print("GLM interval", interval(z.mean(2)[draws].mean(1)))
x = np.stack([((g[:, 9] == a).sum(1) - (g[:, 8] == a).sum(1)) * a for a in (1, -1)], 1)
r = x[np.random.default_rng(2279).integers(240, size=(10000, 240))].sum(1)
print(
    "Correct change, errors avoided, cost interval",
    x.sum(0),
    interval(-r[:, 0] / r[:, 1]),
)
print("Identical opponent restriction")
for i in range(5):
    k = i * 2
    t = w[:, k + 1] - w[:, k]
    print(i, avg(t, (0, 1)) * 100)
print("GLM Panama", v[data["items"] == "sqa-2279", 8, 9])
t = w[:, 9, :8] - w[:, 8, :8]
for a in (-1, 1):
    keep = (g[:, 8] == a).all(1) & (g[:, 9] == 0).all(1)
    print(
        a,
        "component",
        np.nansum(t[keep], (0, 1)) / np.nansum(t, (0, 1)),
        np.nansum(t[keep], (0, 1)) / np.isfinite(t).sum((0, 1)),
    )
print("accuracy wrong abstain", [(g[:, 8:] == a).mean((0, 2)) for a in (1, -1, 0)])
print(
    "missing",
    np.isnan(g).sum(),
    np.isnan(v[:, np.triu_indices(10, 1)[0], np.triu_indices(10, 1)[1]]).sum((0, 1, 3)),
)
print("agreement", (g[:, :, 0] == g[:, :, 1]).sum())
print("complete deltas", du[np.isfinite(u).all(1)].mean(0))
for j in range(2):
    mask = (g[:, 8, j] == -1) & (g[:, 9, j] == 0)
    print("One grader", mask.sum(), v[mask, 8, 9].mean((0, 2)))

# Test the figures and the two primary within-question contrasts.
assert g.shape == (240, 10, 2) and v.shape == (240, 10, 10, 2, 2)
assert (np.isfinite(u).sum(), np.isfinite(u).all(1).sum()) == (2394, 235)
assert (dw[0] < 0).all() and (delta[0] > 0).all()
assert np.all((1 + (-s[0]).argsort(axis=0).argsort(axis=0))[8:] == [[3, 3], [10, 10]])
assert np.all(v[data["items"] == "sqa-2279", 8, 9] == 1)


def error_votes(i):
    mask = (g[:, i] == -1).all(1) & (g[:, i + 1] == 0).all(1)
    return v[mask, i, i + 1]


assert len(error_votes(8)) == 120 and len(error_votes(4)) == 118
assert np.array_equal(error_votes(8).sum((0, 2)), [234, 205])
assert np.array_equal(error_votes(4).sum((0, 2)), [222, 186])
assert np.array_equal(x.sum(0), [-107, 246])
assert np.allclose(delta[0].mean(), 0.25878359)
