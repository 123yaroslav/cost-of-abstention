"""Accounting for tournament slots and matching questions on correct opponents."""

from collections import Counter
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from rule import items, g, data

records = [json.loads(l) for l in Path("replies.jsonl").read_text().splitlines()]
v = data["votes"]
assert [r["item"] for r in records] == items
counts = Counter()
for i, r in enumerate(records):
    rs = r["replies"]
    assert np.array_equal([a is None for a in rs], ~np.isfinite(g[i]).all(1))
    for a, b in combinations(range(10), 2):
        if rs[a] is None or rs[b] is None:
            counts["missing reply"] += 1
            assert np.isnan(v[i, a, b]).all()
        elif rs[a] == rs[b]:
            counts["identical"] += 1
            assert (v[i, a, b] == 0.5).all()
        else:
            counts["nonidentical"] += 1
            counts["unreadable DeepSeek"] += int(np.isnan(v[i, a, b, 0]).sum())
            counts["unreadable Nemotron"] += int(np.isnan(v[i, a, b, 1]).sum())
assert counts["missing reply"] == 53 and counts["identical"] == 324
assert counts["nonidentical"] == 10423
print(counts)
print(
    "Nominal ordered slots",
    240 * 45 * 2 * 2,
    "nonidentical",
    counts["nonidentical"] * 4,
)
n = np.isfinite(v).sum(-1)
w = np.divide(
    np.nansum(v, -1), n, out=np.full_like(n, np.nan, dtype=float), where=n > 0
)
d = w[:, 8, :8] - w[:, 9, :8]
loss = np.nanmean(d, 1)
stratum = (g[:, :8] == 1).all(2).sum(1)
err = (g[:, 8] == -1).all(1) & (g[:, 9] == 0).all(1)
right = (g[:, 8] == 1).all(1) & (g[:, 9] == 0).all(1)
eligible = err | right
print("Correct opponents on error and correct questions, means and distributions")
for m in [err, right]:
    print(stratum[m].mean(), np.bincount(stratum[m]))


# Stratum fixed effects for 0 to 6 unanimously correct opponents.
# Equivalent to the coefficient on withheld error with an intercept per count.
# Strata with one group absent in a resample get zero weight.
def contributions(x, rng):
    n = x.sum()
    repl = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), 10000)])
    which = np.eye(9)[stratum[x]]
    size = repl @ which
    totals = np.stack([repl @ (which * l[:, None]) for l in loss[x].T], axis=-1)
    mean = np.divide(
        totals, size[:, :, None], out=np.zeros_like(totals), where=size[:, :, None] > 0
    )
    return size, mean


rng = np.random.default_rng(20261224)
ne, avgerr = contributions(err, rng)
nc, avgcorrect = contributions(right, rng)
weights = np.divide(ne * nc, ne + nc, out=np.zeros_like(ne), where=ne + nc > 0)
weights /= weights.sum(1, keepdims=True)
adjusted = (weights[:, :, None] * (avgerr - avgcorrect)).sum(1)
dummy = np.eye(9)[stratum[eligible]]
ols = np.linalg.lstsq(np.c_[err[eligible], dummy], loss[eligible], rcond=None)[0][0]
assert np.allclose(ols, adjusted[0])
print("Stratum weights", weights[0])
print("Error minus correct, adjusted for number of correct opponents (pp)")
print(
    100
    * np.column_stack(
        [adjusted[0], np.quantile(adjusted[1:], [0.025, 0.975], axis=0).T]
    )
)
