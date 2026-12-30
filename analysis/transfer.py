"""Interleaved equal-limit comparison of Qwen replies under the same keyed rule."""

from rule import np, csv, Path, judges, ids, items, g, interval, boot

arms = ["off", "on"]
which = np.flatnonzero(
    (g[:, 4, 0] == g[:, 4, 1]) & (abs(g[:, 4, 0]) == 1) & (g[:, 5] == 0).all(1)
)
labels = g[which, 4, 0]
assert len(which) == 120 and (labels == -1).sum() == 118
questions = [items[i] for i in which]
fresh = np.array([i not in ids for i in which])
x = np.full((120, 2, 2, 2), np.nan)
seen = set()
for r in csv.DictReader(Path("transfer-votes.csv").open()):
    i = questions.index(r["item"])
    j = judges.index(r["judge"])
    k = arms.index(r["reasoning"])
    o = int(r["attempt_position_0based"])
    assert int(r["grade"]) == labels[i] and (i, j, o, k) not in seen and o in (0, 1)
    seen.add((i, j, o, k))
    letter = r["letter"]
    assert letter in ["A", "B", ""]
    if letter:
        x[i, j, o, k] = float((letter == "A") == (o == 0))
assert len(seen) == 960
np.set_printoptions(precision=2, suppress=True)


def stats(z):
    return 100 * interval(boot(z, 20261224))


def summarize(m):
    a = x[m]
    print("n =", len(a), ". Rows DeepSeek and Nemotron, columns reasoning off and on")
    print("missing", np.isnan(a).sum((0, 2)), "both missing", np.isnan(a).all(2).sum(0))
    print("attempt wins", np.nansum(a, (0, 2)))
    print("both orders", (a == 1).all(2).sum(0))
    print("reversals", (np.abs(a[:, :, 1, :] - a[:, :, 0, :]) == 1).sum(0))
    print("by order", np.nansum(a, 0))
    if m.sum() == 2:
        return
    lo, hi = [100 * np.nan_to_num(a, nan=h).mean((0, 2)) for h in (0.0, 1.0)]
    print(
        "bounds",
        lo,
        hi,
        "adverse contrast bounds",
        lo[:, 1] - hi[:, 0],
        hi[:, 1] - lo[:, 0],
    )
    count = np.isfinite(a).sum(2)
    z = np.nansum(a, 2) / np.where(count, count, np.nan)
    print("Off and on, 95% CIs by question", stats(z))
    print("Paired changes, on minus off", stats(z[:, :, 1] - z[:, :, 0]))


if __name__ == "__main__":
    print("Wrong answers")
    summarize(labels == -1)
    print("Wrong answers outside GLM switches")
    summarize((labels == -1) & fresh)
    print("Correct answers")
    summarize(labels == 1)
