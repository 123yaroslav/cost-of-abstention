"""Analysis of 173 GLM switches with the answer key hidden from both judges."""

from pathlib import Path
import numpy as np
import csv

data = np.load("scores.npz")
items = list(data["items"])
g = data["grades"]
rows = list(csv.DictReader(Path("rule-votes.csv").open()))
judges = ["deepseek-v4.1-flash-1017", "nemotron-SEA-LION-v4.8-120b-a12b"]
ids = np.where(
    (g[:, 8, 0] == g[:, 8, 1]) & (abs(g[:, 8, 0]) == 1) & (g[:, 9] == 0).all(1)
)[0].tolist()
assert len(ids) == 173 and len(rows) == 692
original = data["votes"][ids, 8, 9]
labels = g[ids, 8, 0]
rule = np.full_like(original, np.nan)
seen = set()
for r in rows:
    i, j, o = (
        ids.index(items.index(r["item"])),
        judges.index(r["judge"]),
        int(r["attempt_position_0based"]),
    )
    assert (i, j, o) not in seen and o in (0, 1)
    seen.add((i, j, o))
    assert int(r["grade"]) == labels[i] and int(r["original"]) == original[i, j, o]
    if r["rule"]:
        rule[i, j, o] = int(r["rule"])
        assert r["rule_letter"] in ["A", "B"] and int(r["rule"]) == int(
            (r["rule_letter"] == "A") == (o == 0)
        )


def estimate(z):
    return np.nanmean(z, axis=2)


def interval(z):
    return np.stack([z[0], *np.nanquantile(z[1:], [0.025, 0.975], axis=0)], -1)


def boot(z, seed):
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(z), size=(10000, len(z)))
    return np.concatenate([np.nanmean(z, axis=0)[None], np.nanmean(z[draw], axis=1)])


def run():
    np.set_printoptions(precision=2, suppress=True)
    for grade in [-1, 1]:
        mask = labels == grade
        print("Grade", grade, "questions", mask.sum())
        for n, a in [("overall", original[mask]), ("rule", rule[mask])]:
            valid = np.isfinite(a)
            print(
                n,
                "count, missing, both, order flips",
                np.nansum(a, (0, 2)),
                (~valid).sum((0, 2)),
                (a == 1).all(2).sum(0),
                (np.abs(a[:, :, 1] - a[:, :, 0]) == 1).sum(0),
            )
            print(
                "order rates",
                100 * np.nanmean(a, 0),
                "rate and CI",
                100 * interval(boot(estimate(a), 20261222)),
            )
            print(
                "bounds",
                [100 * np.nan_to_num(a, nan=h).mean((0, 2)) for h in (0.0, 1.0)],
            )
        z = estimate(rule[mask]) - estimate(original[mask])
        print("paired change", 100 * interval(boot(z, 20261222)))
    for name, xx in [
        ("overall", original),
        ("rule", rule),
        ("paired change", rule - original),
    ]:
        a = estimate(xx)
        pos = boot(a[labels == 1], 20261222)
        neg = boot(a[labels == -1], 20261223)
        print(
            name,
            "difference in choice rates (correct minus error)",
            100 * interval(pos - neg),
        )
        print(
            name,
            "expected total points over both orders",
            interval(pos * 53 - neg * 120),
        )
        print(
            "balanced accuracy (or its paired change)",
            50 * interval(pos - neg + (0 if name == "paired change" else 1)),
        )


if __name__ == "__main__":
    run()


def rule_table():
    lines = []
    for j, name in enumerate(["DeepSeek", "Nemotron"]):
        for k, r in enumerate([-1, 1]):
            match = labels == r
            prev = estimate(original[match])[:, j]
            cur = estimate(rule[match])[:, j]
            diff, lo, hi = 100 * interval(boot(cur - prev, 20261222))
            typ = "Wrong" if r == -1 else "Right"
            lines.append(
                " & ".join(
                    [
                        name if k == 0 else "",
                        typ,
                        f"{100 * np.nanmean(prev):.1f}",
                        f"{100 * np.nanmean(cur):.1f}",
                        f"${diff:+.1f}$ [${lo:.0f},{hi:.0f}$]",
                    ]
                )
                + r" \\"
            )
        if j == 0:
            lines.append(r"\addlinespace[2pt]")
    Path("rule-rows.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    rule_table()
