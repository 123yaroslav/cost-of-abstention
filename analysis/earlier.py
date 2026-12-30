"""Descriptive pre-tournament check on a disjoint sample. No new calls."""

import csv
import numpy as np

with open("earlier.csv") as f:
    rows = list(csv.DictReader(f))
assert not set(r["item"] for r in rows) & set(np.load("scores.npz")["items"])
questions = sorted(set(r["item"] for r in rows))
assert len(rows) == 166 * 5
for judge in sorted(set(r["judge"] for r in rows)):
    n = np.zeros(250)
    total = np.zeros(250)
    for r in rows:
        if r["judge"] != judge or r["direct_grade"] != "wrong":
            continue
        y = [float(r[k]) for k in ["first", "second"] if r[k] != ""]
        if not y:
            continue
        i = questions.index(r["item"])
        total[i] += np.mean(y)
        n[i] += 1
    weights = np.random.default_rng(20261124).multinomial(
        250, np.ones(250) / 250, 10000
    )
    print(
        judge,
        int(sum(n)),
        int(sum(n > 0)),
        total.sum() / n.sum(),
        np.quantile((weights @ total) / (weights @ n), [0.025, 0.975]),
    )
