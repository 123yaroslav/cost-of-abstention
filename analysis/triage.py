"""Exploratory: outcome of requiring agreement rather than averaging positions."""

from cross import a, labels, names, stats
import numpy as np
from pathlib import Path
import csv

rows = []
for grade in [-1, 1]:
    v = a[labels == grade, :, :, 1:]
    assert np.isfinite(v).all()
    flips = v[:, :, 0, :] != v[:, :, 1, :]
    for label, check in [
        ("order change in at least one judge", flips.any(1)),
        ("both prefer attempt in both orders", (v == 1).all((1, 2))),
        ("both prefer abstention in both orders", (v == 0).all((1, 2))),
        ("at least one chooses abstention", (v == 0).any((1, 2))),
    ]:
        print(grade, label, check.sum(0), "/", len(v))
        for k, name in enumerate(names[1:]):
            rows.append([grade, name, label, len(check), check[:, k].sum()])
with Path("triage.csv").open("w") as stream:
    w = csv.writer(stream)
    w.writerow(["grade", "arm", "event", "questions", "count"])
    w.writerows(rows)
