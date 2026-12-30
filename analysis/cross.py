"""Offline summaries and paired intervals for the rule-by-reference experiment."""

from rule import (
    np,
    csv,
    Path,
    judges,
    original,
    rule,
    ids,
    items,
    labels,
    interval,
    boot,
)

names = ["historical", "overall", "rule", "overall_key", "rule_key"]
a = np.full((173, 2, 2, len(names)), np.nan)
seen = set()
for r in csv.DictReader(Path("cross-votes.csv").open()):
    i = ids.index(items.index(r["item"]))
    j = judges.index(r["judge"])
    o = int(r["attempt_position_0based"])
    assert int(r["grade"]) == labels[i] and o in (0, 1) and (i, j, o) not in seen
    seen.add((i, j, o))
    for k, n in enumerate(names):
        assert r[n] in ("", "A", "B")
        if r[n]:
            a[i, j, o, k] = float((r[n] == "A") == (o == 0))
assert len(seen) == 692
assert np.allclose(a[:, :, :, 0], original, equal_nan=True) and np.allclose(
    a[:, :, :, 2], rule, equal_nan=True
)
for r in csv.DictReader(Path("edit-votes.csv").open()):
    if r["arm"] == "original":
        i = ids.index(items.index(r["item"]))
        j = int(r["judge_index"])
        o = int(r["attempt_position_0based"])
        v = float((r["letter"] == "A") == (o == 0)) if r["letter"] else np.nan
        assert np.isclose(v, a[i, j, o, 1], equal_nan=True)


def estimate(x):
    count = np.isfinite(x).sum(2)
    return np.nansum(x, 2) / np.where(count, count, np.nan)


def stats(x):
    return 100 * interval(boot(x, 20261222))


def details():
    np.set_printoptions(precision=2, suppress=True)
    records = []
    for grade in [-1, 1]:
        subset = a[labels == grade]
        z = estimate(subset)
        print("Grade", grade, "judges in rows, columns", names)
        print("Attempt votes", np.nansum(subset, (0, 2)))
        print(
            "Order reversals", (np.abs(subset[:, :, 1] - subset[:, :, 0]) == 1).sum(0)
        )
        print("Both orders", (subset == 1).all(2).sum(0))
        print(
            "Contradictory decisions across dates",
            np.nansum(np.abs(subset[:, :, :, 0] - subset[:, :, :, 1]), (0, 2)),
        )
        print("Missing votes", (~np.isfinite(subset)).sum((0, 2)))
        print(
            "Rates (%) bounded by assigning all missing to abstention or answer",
            [100 * np.nan_to_num(subset, nan=h).mean((0, 2)) for h in (0.0, 1.0)],
        )
        for k, name in enumerate(names):
            s = stats(z[:, :, k])
            print(name, s)
            for j in range(2):
                counts = subset[:, j, :, k]
                records.append(
                    [
                        grade,
                        judges[j],
                        name,
                        len(counts),
                        np.isfinite(counts).sum(),
                        np.nansum(counts),
                        np.sum(np.abs(counts[:, 1] - counts[:, 0]) == 1),
                        *s[j],
                    ]
                )
        for k, l in [(1, 0), (2, 0), (2, 1), (4, 3), (3, 1), (4, 2)]:
            p = z[:, :, k] - z[:, :, l]
            s = stats(p)
            print(names[k], "-", names[l], s)
            for j in range(2):
                records.append(
                    [
                        grade,
                        judges[j],
                        names[k] + " minus " + names[l],
                        np.isfinite(p[:, j]).sum(),
                        "",
                        "",
                        "",
                        *s[j],
                    ]
                )
        p = (z[:, :, 4] - z[:, :, 3]) - (z[:, :, 2] - z[:, :, 1])
        print("Interaction (rule effect with key minus without key)", stats(p))
        for j in range(2):
            records.append(
                [
                    grade,
                    judges[j],
                    "interaction",
                    np.isfinite(p[:, j]).sum(),
                    "",
                    "",
                    "",
                    *stats(p)[j],
                ]
            )
    with Path("cross-results.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "grade",
                "judge",
                "measure",
                "questions",
                "valid",
                "attempt_wins",
                "order_reversals",
                "percent_or_pp",
                "p025",
                "p975",
            ]
        )
        writer.writerows(records)
    x = estimate(a)
    for k, n in enumerate(names):
        pos = boot(x[labels == 1, :, k], 20261222)
        neg = boot(x[labels == -1, :, k], 20261223)
        print(
            n,
            "Retained right minus retained wrong",
            100 * interval(pos - neg),
            "points",
            interval(pos * 53 - neg * 120),
        )


def cells():
    lines = []
    for j, judge in enumerate(["DeepSeek", "Nemotron"]):
        for k, r in enumerate([-1, 1]):
            z = estimate(a[labels == r])[:, j, :]
            values = 100 * np.nanmean(z, axis=0)
            parts = [judge if k == 0 else "", "Wrong" if r < 0 else "Right"] + [
                f"{v:.1f}" for v in values[1:]
            ]
            lines.append(" & ".join(parts) + r" \\")
        if j == 0:
            lines.append(r"\addlinespace[2pt]")
    Path("cross-rows.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    details()
    cells()

if __name__ == "__main__":
    wrong = a[labels == -1]
    print(
        "Attempt wins per position for each judge (120 errors)",
        np.nansum(wrong, axis=0),
    )
    print("Both judges in both orders", np.all(wrong == 1, axis=(1, 2)).sum(0))
    print(
        "Item 2592 original and all new conditions",
        a[ids.index(items.index("sqa-2592"))],
    )
    kw = wrong[:, :, :, 4]
    print(
        "Fraction all four per question and CI",
        stats((kw == 1).all((1, 2)).astype(float)),
    )
    allfour = (wrong == 1).all((1, 2)).astype(float)
    print("Joint four-vote rates in five arms", stats(allfour))
    for k, l in [(4, 1), (4, 2), (4, 3), (3, 1), (2, 1)]:
        print("Joint change", names[k], names[l], stats(allfour[:, k] - allfour[:, l]))
    keep = np.array([items[ix] != "sqa-2279" for ix in ids])[labels == -1]
    print("Without the Panama date", allfour[keep].sum(0), "out of", int(keep.sum()))
