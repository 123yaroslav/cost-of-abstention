"""Enumerate every five-system field with one prompt per opponent model."""

import numpy as np
from itertools import product
from pathlib import Path
import csv

data = np.load("scores.npz")
v, g = data["votes"], data["grades"]
n = np.isfinite(v).sum(-1)
w = np.divide(
    np.nansum(v, -1), n, out=np.full_like(n, np.nan, dtype=float), where=n > 0
)
err = (g[:, 8] == -1).all(1) & (g[:, 9] == 0).all(1)
right = (g[:, 8] == 1).all(1) & (g[:, 9] == 0).all(1)
weights = np.vstack(
    [
        np.ones(240),
        np.random.default_rng(20261224).multinomial(240, np.full(240, 1 / 240), 10000),
    ]
)
pools = [
    [2 * k + i for k, i in enumerate(t)] + [9] for t in product(range(2), repeat=4)
]
pools.append(list(range(10)))
ranks = []


def calc(mask, ix):
    values = w.copy()
    values[mask, 9, :8] = w[mask, 8, :8]
    values[mask, :8, 9] = w[mask, :8, 8]
    values[mask, 9, 8] = values[mask, 8, 9] = 0.5
    vv = values[:, ix][:, :, ix]
    z = (weights @ np.nansum(vv, 2).reshape(240, -1)) / (
        weights @ np.isfinite(vv).sum(2).reshape(240, -1)
    )
    z = z.reshape(-1, len(ix), 2)
    rank = 1 + (z[:, :-1] > z[:, [-1]]).sum(1)
    return z[:, -1], rank


with Path("fields.csv").open("w") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        [
            "opponents_zero_based",
            "judge",
            "case",
            "win_share",
            "rank",
            "gain_pp",
            "ci025",
            "ci975",
            "fraction_rank_improves",
        ]
    )
    for ix in pools:
        old, ref = calc(np.zeros(240, dtype=bool), ix)
        series = []
        for name, change in [
            ("Cautious", np.zeros(240, dtype=bool)),
            ("Restore errors", err),
            ("Restore correct", right),
        ]:
            now, rank = calc(change, ix)
            delta = 100 * (now - old)
            series.append(np.stack([rank[0], delta[0]]))
            for j in [0, 1]:
                writer.writerow(
                    [
                        " ".join(map(str, ix[:-1])),
                        ["DeepSeek", "Nemotron"][j],
                        name,
                        now[0, j],
                        rank[0, j],
                        delta[0, j],
                        *np.quantile(delta[1:, j], [0.025, 0.975]),
                        (rank[1:, j] < ref[1:, j]).mean(),
                    ]
                )
        ranks.append(series)
ranks = np.array(ranks)
print(
    "Rank improved / 16 fields, by restored group and judge",
    (ranks[:-1, 1:, 0, :] < ranks[:-1, :1, 0, :]).sum(0),
)
print("Gain range", ranks[:-1, 1:, 1, :].min(0), ranks[:-1, 1:, 1, :].max(0))
print(
    "Greater gain when errors restored",
    (ranks[:-1, 1, 1, :] > ranks[:-1, 2, 1, :]).sum(0),
)
