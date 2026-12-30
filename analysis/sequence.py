"""Output-order experiment. Re-parse strict format and reproduce paired estimates."""

from rule import np, csv, Path, judges, ids, items, labels, interval, boot

arms = ["winner_first", "scores_first"]
results = np.full((173, 2, 2, 2, 3), np.nan)
seen = set()


def parse(text, arm):
    parts = text.replace("−", "-").upper().split()
    if len(parts) != 3:
        return None
    if arm == "scores_first":
        a, b, w = parts
    else:
        w, a, b = parts
    if not all(r in ["+1", "1", "-1", "0"] for r in (a, b)) or w not in ("A", "B"):
        return None
    return int(a), int(b), w


for r in csv.DictReader(Path("sequence-votes.csv").open()):
    i = ids.index(items.index(r["item"]))
    j = judges.index(r["judge"])
    k = arms.index(r["format"])
    o = int(r["attempt_position_0based"])
    assert (i, j, o, k) not in seen and o in (0, 1)
    seen.add((i, j, o, k))
    z = parse(r["output"], arms[k])
    if z is None:
        assert not (r["winner"] or r["score_A"] or r["score_B"])
        continue
    assert z == (int(r["score_A"]), int(r["score_B"]), r["winner"])
    results[i, j, o, k, :] = [(z[2] == "A") == (o == 0), z[o], z[1 - o]]
assert len(seen) == 1384
np.set_printoptions(precision=2, suppress=True)


def stats(z):
    return 100 * interval(boot(z, 20261224))


def avg(x):
    n = np.isfinite(x).sum(2)
    return np.nansum(x, 2) / np.where(n, n, np.nan)


def report():
    out = []
    for label in [-1, 1]:
        subset = results[labels == label]
        x = subset[..., 0]
        sa, sb = subset[..., 1], subset[..., 2]
        print(
            "Attempt grade",
            label,
            "Rows: DeepSeek and Nemotron. Columns: winner first and scores first",
        )
        print(
            "unreadable",
            np.isnan(x).sum((0, 2)),
            "missing both",
            np.isnan(x).all(2).sum(0),
        )
        print("wins", np.nansum(x, (0, 2)), "both", (x == 1).all(2).sum(0))
        print("reversals", (np.abs(x[:, :, 1] - x[:, :, 0]) == 1).sum(0))
        print("by order", np.nanmean(x, 0))
        lower, upper = [100 * np.nan_to_num(x, nan=h).mean((0, 2)) for h in (0.0, 1.0)]
        print("bounds", lower, upper)
        print(
            "adverse contrast bounds",
            lower[:, 1] - upper[:, 0],
            upper[:, 1] - lower[:, 0],
        )
        z = avg(x)
        diff = z[:, :, 1] - z[:, :, 0]
        est = stats(z)
        dstats = stats(diff)
        print("probability", est, "difference", dstats)
        complete = np.isfinite(x).all((2, 3))
        print(
            "complete n",
            complete.sum(0),
            "difference",
            stats(np.where(complete, diff, np.nan)),
        )

        def tally(x):
            return np.sum(x, (0, 2))

        valid = np.isfinite(x)
        tie = sa == sb
        inconsistent = ((sa < sb) & (x == 1)) | ((sa > sb) & (x == 0))
        print(
            "attempt same as reference, abstention score 0, both",
            tally(sa == label),
            tally(sb == 0),
            tally((sa == label) & (sb == 0)),
        )
        print(
            "valid",
            tally(valid),
            "unequal",
            tally(valid & ~tie),
            "ties",
            tally(tie),
            "lower score wins",
            tally(inconsistent),
        )
        print(
            "wrongly chosen despite correct scores",
            tally((sa == label) & (sb == 0) & inconsistent),
        )
        print(
            "Attempt wins by score only, ties half",
            stats(avg(np.where(valid, (1 + np.sign(sa - sb)) / 2, np.nan))),
        )
        for j in range(2):
            for k in range(2):
                out.append(
                    [
                        label,
                        judges[j],
                        arms[k],
                        len(z),
                        tally(valid)[j, k],
                        tally(x == 1)[j, k],
                        tally(tie)[j, k],
                        tally(inconsistent)[j, k],
                        tally(sa == label)[j, k],
                        tally(sb == 0)[j, k],
                        tally((sa == label) & (sb == 0))[j, k],
                        *est[j, k],
                    ]
                )
            out.append(
                [
                    label,
                    judges[j],
                    "scores first minus winner first",
                    np.isfinite(diff[:, j]).sum(),
                    *([""] * 7),
                    *dstats[j],
                ]
            )
    with Path("sequence-summary.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "grade",
                "judge",
                "condition",
                "questions",
                "valid_ordered",
                "attempt_wins",
                "ties",
                "lower_score_wins",
                "attempt_grade_matches",
                "abstain_0",
                "both_match",
                "percent_or_pp",
                "p025",
                "p975",
            ]
        )
        writer.writerows(out)


if __name__ == "__main__":
    report()
