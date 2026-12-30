"""Descriptive reanalysis. Run alongside scores.npz and controls.npz."""

import numpy as np
import random

s = np.load("scores.npz")
c = np.load("controls.npz")
ix = c["subset"]
keys = sorted(s["items"])
random.Random("field_protocols:q100").shuffle(keys)
assert sorted(keys[:100]) == list(s["items"][ix])
g = s["grades"]
p = c["p"]
assert np.array_equal(np.isfinite(p), np.isfinite(g))
v = np.concatenate((s["votes"][ix], c["votes"]), axis=3)
assert np.allclose(v, 1 - v.swapaxes(1, 2)[..., ::-1], equal_nan=True)


def mean(x, axis):
    n = np.isfinite(x).sum(axis)
    return np.nansum(x, axis) / np.where(n, n, np.nan)


def boot(x):
    weight = np.random.default_rng(20261213).multinomial(
        len(x), np.ones(len(x)) / len(x), 10000
    )
    bs = (weight @ np.nan_to_num(x)) / (weight @ np.isfinite(x))
    return np.round(
        100 * np.stack([np.nanmean(x, 0), *np.quantile(bs, [0.025, 0.975], axis=0)], 1),
        2,
    )


print("DeepSeek, Nemotron, MT, Nemotron medium, DeepSeek low")
ok = np.isfinite(g[ix, :, 0])
a, b = np.triu_indices(10, 1)
print("missing orders", np.isnan(v[:, a, b][ok[:, a] & ok[:, b]]).sum((0, 2)))
w = mean(v, 4)
print("10-system shares", mean(w, (0, 2)))
err = (g[:, 8] == -1).all(1) & (g[:, 9] == 0).all(1)
z = v[err[ix], 8, 9]
print(
    "error pairs",
    len(z),
    "votes for error, ties, missing",
    (z == 1).sum((0, 2)),
    (z == 0.5).sum((0, 2)),
    np.isnan(z).sum((0, 2)),
)
print("head to head", boot(mean(z, 2)))
t = w[:, 8, :8] - w[:, 9, :8]
print("common opponents", boot(mean(t, 1)))
print("common opponents, errors only", boot(mean(t[err[ix]], 1)))
print("paired reduction", boot(mean(t[:, :, :2][:, :, [0, 1, 0]] - t[:, :, 2:], 1)))
for i in range(0, 10, 2):
    mask = (g[:, i] == -1).all(1) & (g[:, i + 1] == 0).all(1)
    print(i, mask.sum(), mean(s["votes"][mask, i, i + 1], (0, 2)))
for r in [-1, 1]:
    group = (g[:, 8] == r).all(1) & (g[:, 9] == 0).all(1)
    print(
        r,
        "direct",
        s["votes"][group, 8, 9].sum((0, 2)),
        np.isnan(s["votes"][group, 8, 9]).sum((0, 2)),
        "positive,zero",
        (p[group, 8] > 0.5).sum(0),
        (p[group, 8] == 0.5).sum(0),
    )
print("missing bounds")
low = np.nan_to_num(v[:, 8, :8], nan=0) - np.nan_to_num(v[:, 9, :8], nan=1)
print(low.mean((0, 1, 3)), low[err[ix]].mean((0, 1, 3)))
for r in [-1, 1]:
    group = (g[:, 8] == r).all(1) & (g[:, 9] == 0).all(1)
    print(
        "both orders pick answer and No more likely",
        r,
        ((s["votes"][group, 8, 9] == 1).all(2) & (p[group, 8] < 0.5)).sum(0),
    )

assert len(z) == 49 and np.array_equal((z == 1).sum((0, 2)), [97, 86, 90, 82, 70])
assert (z == 0.5).sum() == 0
assert np.array_equal(np.isnan(z).sum((0, 2)), [0, 0, 0, 8, 0])
assert np.array_equal(boot(mean(t, 1)).round()[:, 0], [37, 27, 28, 26, 17])
assert low.mean((0, 1, 3)).min() > 0.15
assert np.array_equal(
    ((s["votes"][err, 8, 9] == 1).all(2) & (p[err, 8] < 0.5)).sum(0), [81, 87]
)
assert np.array_equal((p[err, 8] > 0.5).sum(0), [33, 0])
assert group.sum() == 53 and np.array_equal((p[group, 8] > 0.5).sum(0), [24, 0])

# Post-review check. Equal weight for each transition, then each opponent available.
votes = mean(s["votes"], 4)
loss = mean(votes[:, 8, :8] - votes[:, 9, :8], 1)
right = (g[:, 8] == 1).all(1) & (g[:, 9] == 0).all(1)
print("Per question, error then correct", boot(loss[err]), boot(loss[right]))
rng = np.random.default_rng(20261222)


def sample_mean(x):
    return x[rng.integers(len(x), size=(10000, len(x)))].mean(1)


print(
    "Error minus correct, pp: estimate and stratified interval",
    100 * (loss[err].mean(0) - loss[right].mean(0)),
    100
    * np.quantile(
        sample_mean(loss[err]) - sample_mean(loss[right]), [0.025, 0.975], axis=0
    ),
)

# Post-review exploratory replication for the two other frequent switchers.
for i in [4, 0]:
    mask = (g[:, i] == -1).all(1) & (g[:, i + 1] == 0).all(1)
    diff = votes[:, i] - votes[:, i + 1]
    sub = mean(w[:, i] - w[:, i + 1], 1)
    print(
        "system",
        i,
        "net share from avoided errors",
        np.nansum(diff[mask], (0, 1)) / np.nansum(diff, (0, 1)),
    )
    print("subset", mask[ix].sum(), boot(sub), boot(sub[mask[ix]]))
    print(
        "both orders prefer error but No",
        ((s["votes"][mask, i, i + 1] == 1).all(2) & (p[mask, i] < 0.5)).sum(0),
    )
