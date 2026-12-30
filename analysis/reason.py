"""Paired reasoning-and-budget control with the reference and the same explicit rule."""

from cross import a, labels, estimate, ids, items, judges, np, csv, Path, boot, interval

x = np.full_like(a[:, :, :, 4], np.nan)
seen = set()
for r in csv.DictReader(Path("reason-votes.csv").open()):
    i = ids.index(items.index(r["item"]))
    j = judges.index(r["judge"])
    o = int(r["original_position_0based"])
    assert (i, j, o) not in seen and o in (0, 1) and r["arm"] == "rule_key"
    seen.add((i, j, o))
    assert r["letter"] in ("", "A", "B")
    if r["letter"]:
        x[i, j, o] = float((r["letter"] == "A") == (o == 0))
assert len(seen) == 692
np.set_printoptions(precision=2, suppress=True)


def stats(z):
    return 100 * interval(boot(z, 20261224))


for grade in [-1, 1]:
    base = a[labels == grade, :, :, 4]
    now = x[labels == grade]
    print("Grade", grade)
    print(
        "missing",
        np.isnan(now).sum((0, 2)),
        "missing both",
        np.isnan(now).all(2).sum(0),
    )
    print("attempt wins", np.nansum(now, (0, 2)))
    print("both orders", (now == 1).all(2).sum(0))
    print("reversals", (np.abs(now[:, :, 1] - now[:, :, 0]) == 1).sum(0))
    print("wins by position", np.nansum(now, 0), "rates", np.nanmean(now, 0))
    print("bounds", [100 * np.nan_to_num(now, nan=h).mean((0, 2)) for h in (0.0, 1.0)])
    print("New rate", stats(estimate(now)))
    print("Change", stats(estimate(now) - estimate(base)))
    print(
        "All four choose answer (bounds)",
        [(np.nan_to_num(now, nan=h) == 1).all((1, 2)).sum() for h in (0.0, 1.0)],
    )
    print(
        "All four choose abstention (bounds)",
        [(np.nan_to_num(now, nan=h) == 0).all((1, 2)).sum() for h in (0.0, 1.0)],
    )
    print("Both orders missing for either judge", np.isnan(now).any((1, 2)).sum())
print("Lighthouse", x[ids.index(items.index("sqa-2592"))])
