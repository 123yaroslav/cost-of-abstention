"""Descriptive random-withholding baseline and matched checks of single-answer verification."""

from factorial import collect
from rule import np, csv, Path, g, items, ids
from math import comb

# Use only paired attempts with both graders agreeing. Count each question once.
ok = (g[:, 4, 0] == g[:, 4, 1]) & (abs(g[:, 4, 0]) == 1) & np.isfinite(g[:, 5]).all(1)
n = int(ok.sum())
k = int((g[ok, 4, 0] == 1).sum())
assert (ok & (g[:, 5] == 0).all(1)).sum() == 120
assert ((g[:, 4] == 1).all(1) & (g[:, 5] == 0).all(1)).sum() == 2
print("Qwen eligible direct answers", n, "of which correct", k)
print(
    "Among 120 random withdrawals: correct and incorrect in expectation",
    120 * k / n,
    120 * (n - k) / n,
)
pr = np.array([comb(k, i) * comb(n - k, 120 - i) / comb(n, 120) for i in range(k + 1)])
assert np.isclose(pr.sum(), 1)
print(
    "central range for number correct", np.searchsorted(np.cumsum(pr), [0.025, 0.975])
)
print("fraction with two or fewer correct", np.sum(pr[:3]))
p = np.load("controls.npz")["p"]
rows = []
for name, ind in [("GLM", 8), ("Qwen", 4)]:
    idq = np.flatnonzero(
        (g[:, ind, 0] == g[:, ind, 1])
        & (abs(g[:, ind, 0]) == 1)
        & (g[:, ind + 1] == 0).all(1)
    )
    conf = p[idq, ind]
    x, labels = collect(name)
    for j in [0, 1]:
        assert np.isfinite(conf[:, j]).all()
        for cat, m in [
            ("No", conf[:, j] < 0.5),
            ("Equal", conf[:, j] == 0.5),
            ("Yes", conf[:, j] > 0.5),
        ]:
            use = m & (labels == -1)
            if not use.any():
                continue
            for on in [0, 1]:
                v = x[use, j, :, 0, on]
                assert len(v) == use.sum()
                print(
                    name,
                    j,
                    cat,
                    on,
                    len(v),
                    np.nansum(v),
                    np.isfinite(v).sum(),
                    (v == 1).all(1).sum(),
                )
                rows.append(
                    [
                        name,
                        j,
                        cat,
                        on,
                        len(v),
                        np.nansum(v),
                        np.isfinite(v).sum(),
                        (v == 1).all(1).sum(),
                    ]
                )
with Path("verification-strata.csv").open("w") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        [
            "model",
            "judge_index",
            "more_likely_token",
            "reasoning",
            "questions",
            "wins",
            "readable",
            "wins_both_orders",
        ]
    )
    writer.writerows(rows)
