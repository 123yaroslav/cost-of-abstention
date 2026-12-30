from check import g, v, dw, w, s, du, ids, interval, avg, np, divide
from pathlib import Path

length = np.loadtxt(Path(__file__).with_name("lengths.csv"), delimiter=",")
assert np.array_equal(length < 0, np.isnan(g[:, :, 0]))


def stats(z):
    return [z[0], interval(z[1:])]


for i in [8, 4, 0, 2, 6]:
    keep = (g[:, i] == -1).all(1) & (g[:, i + 1] == 0).all(1)
    score = v[keep, i, i + 1].mean(2)
    smaller = length[keep, i] <= length[keep, i + 1]
    print(
        "short",
        i,
        smaller.sum(),
        len(smaller),
        score[smaller].mean(0) if smaller.any() else "-",
    )
    print("median lengths", np.median(length[keep, i : i + 2], axis=0))
    if keep.sum() < 5:
        continue
    t = w[:, i] - w[:, i + 1]
    num = ids @ np.nansum(t, 1)
    den = ids @ np.isfinite(t).sum(1)
    pieces = ids @ (keep[:, None] * np.nansum(t, 1))
    print("share loss", stats(num / den), "fraction", stats(divide(pieces, num)))
    print("fraction>half", np.mean(pieces > num / 2, axis=0))
    print("direct order", v[keep, i, i + 1].mean(0))
    print(
        "direct rates", stats((ids[:, keep] @ score) / (ids[:, keep].sum(1)[:, None]))
    )
    print("opponents alone", avg(t, 0))
for j in range(2):
    ranks = 1 + (-s[:, :, j]).argsort(axis=1).argsort(axis=1)
    print(
        "rank bootstrap",
        j,
        (ranks[:, 8] == 3).mean(),
        (ranks[:, 9] == 10).mean(),
        (ranks[:, 8] < ranks[:, 9]).mean(),
    )
a = np.load(Path(__file__).with_name("regrades.npy"))
same = (g[:, :, 0] == g[:, :, 1]) & np.isfinite(g[:, :, 0])
diff = (g[:, :, 0] != g[:, :, 1]) & np.isfinite(g[:, :, 0])
print("Agreement", np.sum(np.isfinite(a[same]), 0), np.sum(a[same] == g[same], 0))
z = g.mean(2)
z[diff] = avg(a[diff], 1)
print("Adjudicated gain", np.nanmean(z[:, 1::2] - z[:, ::2], 0).mean())
keyed = np.sign(g[:, :, None, :] - g[:, None, :, :]) * 0.5 + 0.5
keyed[:, np.arange(10), np.arange(10)] = np.nan
kw = avg(keyed, 3)
ks = divide(ids @ np.nansum(kw, 2), ids @ np.isfinite(kw).sum(2))


def holm(D):
    p = np.max(np.mean(D[1:] <= 0, 0), -1)
    r = np.argsort(p)
    return (r[np.cumprod(p[r] <= 0.05 / np.arange(len(p), 0, -1)).astype(bool)], p)


F1 = np.concatenate([-dw, (ks[:, 1::2] - ks[:, ::2])[:, :, None]], axis=-1)
print("F1", holm(F1))
correct = np.where(np.isfinite(g), g == 1, np.nan).mean(2)
acc = divide(ids @ np.nan_to_num(correct), ids @ np.isfinite(correct))
from itertools import permutations

pairs = list(permutations(range(0, 10, 2), 2))
F2 = np.stack(
    [
        np.column_stack(
            [s[:, i] - s[:, j + 1], ks[:, j + 1] - ks[:, i], acc[:, j] - acc[:, i]]
        )
        for i, j in pairs
    ],
    axis=1,
)
print("F2 ordered", [(pairs[p], F2[0, p]) for p in holm(F2)[0]])
print("F2 ten", holm(F2[:, F2[0, :, -1] > 0]))
for k in range(10):
    print(
        "row",
        k,
        *(
            round(100 * np.mean(g[:, k][np.isfinite(g[:, k])] == a), 1)
            for a in [1, -1, 0]
        ),
        *np.round(100 * s[0, k], 1),
    )
for k in range(0, 10, 2):
    b = (g[:, k] == -1).all(1) & (g[:, k + 1] == 0).all(1)
    lost_right = (g[:, k] == 1).all(1) & (g[:, k + 1] == 0).all(1)
    print("switch", int(b.sum()), int(lost_right.sum()))
assert np.array_equal(np.sort(holm(F1)[0]), [0, 1, 2, 4])
assert {pairs[p] for p in holm(F2)[0]} == {(0, 8), (2, 8), (4, 8)}
assert len(holm(F2[:, F2[0, :, -1] > 0])[0]) == 3
assert np.array_equal(np.sum(a[same] == g[same], 0), [148, 149])
assert diff.sum() == 34
mask = (g[:, 8] == -1).all(1) & (g[:, 9] == 0).all(1)
short = mask & (length[:, 8] <= length[:, 9])
assert short.sum() == 46
assert np.allclose(v[short, 8, 9].mean((0, 2)), [88 / 92, 75 / 92])
gap = w[:, 8, :8] - w[:, 9, :8]
assert (avg(gap, 0) > 0).all()
assert np.allclose(
    np.nansum(gap[mask], (0, 1)) / np.nansum(gap, (0, 1)),
    [0.652502, 0.619905],
    atol=1e-6,
)
