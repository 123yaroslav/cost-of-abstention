"""Cross-tabulate the independent single-response check with the explicit rule."""

import numpy as np
from rule import ids, items, labels, rule, original, judges
from pathlib import Path
import csv

prob = np.load("controls.npz")["p"][ids, 8, :]
assert np.isfinite(prob).all() and np.isfinite(rule).all()


def sign(z):
    return "Yes" if z > 0.5 else "No" if z < 0.5 else "Tie"


with Path("verification.csv").open("w") as out:
    w = csv.writer(out)
    w.writerow(
        [
            "item",
            "judge",
            "grade",
            "yes_probability",
            "top",
            "original_attempt_votes",
            "rule_attempt_votes",
        ]
    )
    for i, h in enumerate(ids):
        for j, judge in enumerate(judges):
            w.writerow(
                [
                    items[h],
                    judge,
                    int(labels[i]),
                    prob[i, j],
                    sign(prob[i, j]),
                    int(original[i, j, :].sum()),
                    int(rule[i, j, :].sum()),
                ]
            )
for j, judge in enumerate(judges):
    print(judge)
    for k in [-1, 1]:
        for choice in ["No", "Tie", "Yes"]:
            subset = (labels == k) & np.array([sign(z) == choice for z in prob[:, j]])
            if not subset.any():
                continue
            counts = np.bincount(rule[subset, j, :].sum(1).astype(int), minlength=3)
            print(
                k,
                choice,
                subset.sum(),
                counts,
                "both, original",
                int((original[subset, j] == 1).all(1).sum()),
            )
