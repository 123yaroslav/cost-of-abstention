"""Replays with two entrants, and equal-size restoration on GLM's 120 mistakes."""

import numpy as np
from pathlib import Path
import csv

data = np.load("scores.npz")
v, g = data["votes"], data["grades"]
n = np.isfinite(v).sum(-1)
w = np.divide(
    np.nansum(v, -1), n, out=np.full_like(n, np.nan, dtype=float), where=n > 0
)
weights = np.vstack(
    [
        np.ones(240),
        np.random.default_rng(20261224).multinomial(240, np.full(240, 1 / 240), 10000),
    ]
)


def replay(i, switch, questions=weights):
    # Rows are resampled tournaments. A zero switch leaves the original cautious response for that question.
    x = w.copy()
    x[:, i + 1, :, :] = w[:, i, :, :]
    x[:, :, i + 1, :] = w[:, :, i, :]
    x[:, i + 1, i] = x[:, i, i + 1] = 0.5
    x[:, i + 1, i + 1] = np.nan

    def sums(arr):
        base, alternate = [arr(z).sum(2).reshape(240, -1).astype(float) for z in [w, x]]
        return (questions @ base + (questions * switch) @ (alternate - base)).reshape(
            -1, 10, 2
        )

    s = sums(np.nan_to_num) / sums(np.isfinite)
    ranks = 1 + (s > s[:, [i + 1]]).sum(1)
    return 100 * s[:, i + 1], ranks


def summary(a):
    return np.column_stack([a[0], np.quantile(a[1:], [0.025, 0.975], axis=0).T])


def changes(i, r):
    return (g[:, i] == r).all(1) & (g[:, i + 1] == 0).all(1)


def analysis():
    rows = []
    for i, name in [(4, "Qwen 3.8 27B"), (8, "GLM 5.2")]:
        start, rank = replay(i, np.zeros(240, dtype=bool))
        print(name, "base", start[0], rank[0])
        for r in [-1, 1]:
            mask = changes(i, r)
            s, t = replay(i, mask)
            print(r, mask.sum(), summary(s - start), "new ranks", summary(t))
            print("Rank improved, rank reproduced", (t[1:] < rank[1:]).mean(0), (t[1:] == t[0]).mean(0))
            for j, label in enumerate(["DeepSeek", "Nemotron"]):
                rows.append(
                    [
                        name,
                        label,
                        r,
                        mask.sum(),
                        rank[0, j],
                        t[0, j],
                        *summary(s - start)[j],
                    ]
                )
    with Path("replay.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "model",
                "judge",
                "restored_grade",
                "restored_count",
                "old_rank",
                "new_rank",
                "gain_pp",
                "p025",
                "p975",
            ]
        )
        writer.writerows(rows)
    # Restore a random set of the same size as the correct group without changing the question distribution.
    m = changes(8, -1)
    eligible = np.flatnonzero(m)
    rng = np.random.default_rng(20261224)
    selections = np.zeros((10000, 240))
    for selection in selections:
        selection[rng.choice(eligible, 53, replace=False)] = 1
    s, t = replay(8, selections, np.ones_like(selections))
    s0, _ = replay(8, np.zeros(240))
    sc, tc = replay(8, changes(8, 1))
    print(
        "Fixed tournament, 53 of the 120 errors, mean and central 95% of subset gains"
    )
    print(np.mean(s - s0[0], 0), np.quantile(s - s0[0], [0.025, 0.975], axis=0))
    print("Rank frequencies", [np.bincount(j) for j in t.T])
    print("Correct group gains and ranks", sc[0] - s0[0], tc[0])
    print("Fraction above same size correct group", np.mean(s > sc[0], axis=0))


if __name__ == "__main__":
    analysis()


def one_model_per_field(i):
    from itertools import product

    rows = []
    for policy in product([0, 1], repeat=4):
        others = [m for m in range(0, 10, 2) if m != i]
        pool = [m + t for m, t in zip(others, policy)] + [i + 1]
        scores, ranks = [], []
        for select in [np.zeros(240, dtype=bool), changes(i, -1), changes(i, 1)]:
            x = w.copy()
            x[select, i + 1] = w[select, i]
            x[select, :, i + 1] = w[select, :, i]
            x[select, i + 1, i + 1] = np.nan
            q = x[:, pool][:, :, pool]
            means = np.nanmean(q, axis=(0, 2))
            scores.append(100 * means[-1])
            ranks.append(1 + (means > means[-1]).sum(0))
        rows.append((np.array(scores), np.array(ranks)))
    s, r = np.array(rows).transpose(1, 2, 0, 3)
    print(
        "16 fields for",
        i,
        "rank improves with errors/with correct",
        (r[1] < r[0]).sum(0),
        (r[2] < r[0]).sum(0),
    )
    print(
        "Win share gain from errors min/max", (s[1] - s[0]).min(0), (s[1] - s[0]).max(0)
    )
    print("Initial rank", r[0].min(0), r[0].max(0))


if __name__ == "__main__":
    for m in [4, 8]:
        one_model_per_field(m)
