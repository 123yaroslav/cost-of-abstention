"""Head-to-head comparison of the original versus the constructed foil, without a key."""

from rule import np, csv, Path, judges, ids, items, labels, interval, boot

questions = [items[i] for i, r in zip(ids, labels) if r == 1]
arms = ["overall", "rule"]
a = np.full((53, 2, 2, 2), np.nan)
seen = set()
for r in csv.DictReader(Path("duel-votes.csv").open()):
    i = questions.index(r["item"])
    j = judges.index(r["judge"])
    k = arms.index(r["arm"])
    o = int(r["original_position_0based"])
    assert (i, j, o, k) not in seen and o in (0, 1)
    seen.add((i, j, o, k))
    letter = r["letter"]
    assert letter in ["A", "B", ""]
    if letter:
        a[i, j, o, k] = float((letter == "A") == (o == 0))
assert len(seen) == 424
np.set_printoptions(precision=2, suppress=True)
print("Rows are DeepSeek, Nemotron; columns overall and rule")
print("missing", np.isnan(a).sum((0, 2)))
print("original chosen", np.nansum(a, (0, 2)))
print("both orders", (a == 1).all(2).sum(0))
print("reversals", (np.abs(a[:, :, 1, :] - a[:, :, 0, :]) == 1).sum(0))
print("wins by position", np.nansum(a, 0), "rates", np.nanmean(a, 0))
print(
    "bounds by treating missing as loss or win",
    [100 * np.nan_to_num(a, nan=h).mean((0, 2)) for h in (0.0, 1.0)],
)
z = np.nanmean(a, axis=2)
print("Overall and rule. Mean, lower, upper.", 100 * interval(boot(z, 20261224)))
print("Rule minus overall", 100 * interval(boot(z[:, :, 1] - z[:, :, 0], 20261224)))
