"""Reproduce the complete audit offline. Run from the source directory."""

from contextlib import redirect_stdout
import io

with redirect_stdout(io.StringIO()):
    from robustness import (
        g,
        v,
        w,
        ids,
        ks,
        s,
        F1,
        F2,
        pairs,
        length,
        short,
        avg,
        divide,
        dw,
        np,
    )
from pathlib import Path
import csv

np.set_printoptions(precision=3, suppress=True)
p = np.load("controls.npz")["p"]
items = np.load("scores.npz")["items"]
judge = ["DeepSeek", "Nemotron"]
systems = ["Gemma 4 26B", "Gemma 4 31B", "Qwen 3.8 27B", "Qwen 3.5 397B", "GLM 5.2"]
order = [8, 4, 0, 2, 6]


def ci(z, scale=100):
    return np.round(
        scale * np.stack([z[0], *np.nanquantile(z[1:], [0.025, 0.975], axis=0)], -1), 3
    )


def stats(a):
    return divide(ids @ np.nan_to_num(a), ids @ np.isfinite(a))


def boot(a, seed=20261224):
    rng = np.random.default_rng(seed)
    z = a[rng.integers(len(a), size=(10000, len(a)))]
    return np.concatenate([a.mean(0)[None], z.mean(1)], axis=0)


def switch(i, r):
    return (g[:, i] == r).all(1) & (g[:, i + 1] == 0).all(1)


def holm(d):
    raw = np.max(np.mean(d[1:] <= 0, 0), -1)
    idx = raw.argsort()
    adj = np.ones_like(raw)
    adj[idx] = np.minimum(
        1, np.maximum.accumulate(raw[idx] * np.arange(len(idx), 0, -1))
    )
    return raw, adj


def graded_rates():
    valid = np.isfinite(g).sum((0, 2))
    right, wrong, abstain = [(g == r).sum((0, 2)) / valid for r in [1, -1, 0]]
    precision = right / (right + wrong)
    f1 = 2 * right / (2 - abstain)
    return np.column_stack(
        [right, wrong, abstain, precision, f1, right - wrong, ks[0], s[0]]
    )


grades = graded_rates()
print("Correct, wrong, abstain, precision, F1, utility, keyed wins, two win shares")
print(np.round(100 * grades, 2))
print(
    "Within (direct lead both judges in points, reverse keyed lead in fractions), raw/adjusted p",
    F1[0],
    holm(F1),
)
ten = F2[0, :, -1] > 0
print(
    "Between (direct lead, reverse keyed lead, direct accuracy advantage of second model)"
)
for k, d, raw, adj in zip(np.flatnonzero(ten), F2[0, ten], *holm(F2[:, ten])):
    print(pairs[k], 100 * d, raw, adj)
print("Ordered", holm(F2)[1])
reports = []


def report(label, name, series, scale=100):
    z = ci(series, scale)
    print(label, z)
    for j, row in enumerate(z):
        reports.append([name, label, judge[j], *row])


for i in order:
    name = systems[i // 2]
    err, right = switch(i, -1), switch(i, 1)
    t = w[:, i] - w[:, i + 1]
    diff = avg(t, 1)
    tot = np.nansum(t, 1)
    den = ids @ tot
    print(name, err.sum(), right.sum())
    report("Common lead (pp)", name, divide(den, ids @ np.isfinite(t).sum(1)))
    report("Full win share change (pp)", name, dw[:, i // 2], 1)
    both = (
        (g[:, i] == g[:, i + 1]).all(1)
        & (g[:, i, 0] == g[:, i, 1])
        & (abs(g[:, i, 0]) == 1)
    )
    print("Same unanimous attempted grade", both.sum())
    report("Lead on unchanged grade (pp)", name, boot(diff[both]))
    for m, kind in [(err, "Error"), (right, "Correct"), (~(err | right), "Other")]:
        if not m.any():
            continue
        report(
            kind + " contribution (pp)",
            name,
            divide(ids @ (tot * m[:, None]), ids @ np.isfinite(t).sum(1)),
        )
        report(kind + " loss share (%)", name, divide(ids @ (tot * m[:, None]), den))
        if kind == "Other":
            continue
        report(kind + " loss per question (pp)", name, boot(diff[m]))
        hh = v[m, i, i + 1]
        assert np.isfinite(hh).all()
        report(kind + " chosen (%)", name, boot(hh.mean(2)))
        print(kind, "first then second", hh.mean(0) * 100)
        for pos in [0, 1]:
            report(kind + [" first (%)", " second (%)"][pos], name, boot(hh[:, :, pos]))
    # Random thinning at the same coverage on the paired sample, pooled grades.
    a = g[:, i : i + 2]
    a = a[np.isfinite(a).all((1, 2))]
    u = a.mean((0, 2))
    att = (a != 0).mean((0, 2))
    baseline = u[0] * att[1] / att[0]
    print(
        "Observed, random gain, fraction",
        100 * (u[1] - u[0]),
        100 * (baseline - u[0]),
        (baseline - u[0]) / (u[1] - u[0]),
    )
print("GLM direct vs cautious")
err, right = switch(8, -1), switch(8, 1)
report("Short errors chosen (%)", "GLM", boot(v[short, 8, 9].mean(2)))
loss = avg(w[:, 8, :8] - w[:, 9, :8], 1)
report(
    "Error minus correct loss (pp)",
    "GLM",
    boot(loss[err]) - boot(loss[right], 20261225),
)
report(
    "Correct minus error choice (pp)",
    "GLM",
    boot(w[right, 8, 9], 20261225) - boot(w[err, 8, 9]),
)
print("Exclude disputed date")
keep = items != "sqa-2279"
print(loss[err & keep].mean(0), w[err & keep, 8, 9].mean(0))
gross = np.nansum(w[:, 8, :8] - w[:, 9, :8], 1)
print("worst 12 relabelled", np.sort(gross[err], axis=0)[:-12].sum(0) / gross.sum(0))
print(
    "Five-system and ten-system replays: replace GLM one question at a time, update opponents too"
)
for pool in [[0, 2, 4, 6, 9], list(range(10)), list(range(8)) + [9]]:
    for name, mask in [
        ("Cautious", np.zeros(240, bool)),
        ("Restore errors", err),
        ("Restore correct", right),
        ("Direct", np.ones(240, bool)),
    ]:
        if len(pool) == 10 and name == "Direct":
            continue
        v2 = w.copy()
        v2[mask, 9, :8] = w[mask, 8, :8]
        v2[mask, :8, 9] = w[mask, :8, 8]
        v2[mask, 9, 8] = 0.5
        v2[mask, 8, 9] = 0.5
        vv = v2[:, pool][:, :, pool]
        z = divide(
            ids @ np.nansum(vv, 2).reshape(240, -1),
            ids @ np.isfinite(vv).sum(2).reshape(240, -1),
        ).reshape(-1, len(pool), 2)
        rank = 1 + (z[:, :-1] > z[:, [-1]]).sum(1)
        print(len(pool), name, ci(z[:, -1]), ci(rank, 1))
print("Attempt versus attempt")
good, bad = [(g == r).all(2) for r in [1, -1]]
yesno = np.where((good[:, :, None] & bad[:, None, :])[:, :, :, None], w, np.nan)
print(np.isfinite(yesno).sum((0, 1, 2)))
report(
    "Correct vs incorrect (%)",
    "All",
    divide(ids @ np.nansum(yesno, (1, 2)), ids @ np.isfinite(yesno).sum((1, 2))),
)
# Matched prompt: same question and the identical GLM abstention vs other systems.
a, b = [avg(np.where(z[:, :8, None], w[:, :8, 9], np.nan), 1) for z in [good, bad]]
same = (g[:, 9] == 0).all(1) & np.isfinite(a).all(1) & np.isfinite(b).all(1)
print("Same GLM abstention and both grades among eight opponents", same.sum())
for lab, q in zip(["Correct", "Error", "Correct minus error"], [a, b, a - b]):
    report(lab + " vs same abstention", "All", boot(q[same]))
# Match a particular model and question if the two direct/cautious attempts differ in correctness.
for j in range(2):
    print(
        "Verifier wins, ties, losses",
        [
            (len(y), (y > 0.5).sum(), (y == 0.5).sum(), (y < 0.5).sum())
            for y in [p[err, 8, j], p[right, 8, j]]
        ],
    )
    both = (v[:, 8, 9, j] == 1).all(1) & err
    print(
        "Both and No, tie, Yes",
        [
            (p[both, 8, j] < 0.5).sum(),
            (p[both, 8, j] == 0.5).sum(),
            (p[both, 8, j] > 0.5).sum(),
        ],
    )


def auc(pos, neg):
    a = np.sign(p[pos, 8, None, :] - p[neg, 8, :]) * 0.5 + 0.5
    rng = np.random.default_rng(20261224)
    x, y = [rng.multinomial(n, np.ones(n) / n, 10000) / n for n in a.shape[:2]]
    return np.vstack(
        [
            a.mean((0, 1)),
            np.column_stack([((x @ a[:, :, j]) * y).sum(1) for j in [0, 1]]),
        ]
    )


report("Verifier AUROC", "GLM", auc(right, err), 1)
with open("intervals.csv", "w") as f:
    out = csv.writer(f)
    out.writerow(["Model", "Estimand", "Judge", "Estimate", "Low", "High"])
    out.writerows(reports)

# Compare attempts from the same model against exactly the same outside
# abstentions, only if answer correctness flips between its two prompts.
triples = []
for k in range(len(items)):
    others = np.where((g[k] == 0).all(1))[0]
    flips = [x for x in range(10) if good[k, x] and bad[k, x ^ 1]]
    if len(others) and flips:
        triples.append(
            np.nanmean([w[k, [x, x ^ 1], y] for x in flips for y in others], 0)
        )
triples = np.stack(triples)
print(
    "Same question, same answerer and same outside abstention",
    len(triples),
    ci(boot(triples[:, 0] - triples[:, 1])),
)


# Zero is an exact boundary. Use Wilson on both-order successes as a secondary summary.
def wilson(success, n):
    z = 1.95996398454
    phat = success / n
    return (
        phat
        + z * z / (2 * n)
        + np.array([-1, 1]) * z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    ) / (1 + z * z / n)


for kind in [err, right]:
    for j in [0, 1]:
        wins = (v[kind, 8, 9, j] == 1).all(1).sum()
        print(wins, kind.sum(), wilson(wins, kind.sum()))
# Descriptive sensitivity to grade noise. Do not select which labels are valid from votes.
for n in (1, 5, 12):
    print(
        "Worst proportion after relabelling",
        n,
        np.sort(gross[err], axis=0)[:-n].sum(0) / gross.sum(0),
    )
for i in [8, 4, 0, 2, 6]:
    for grader in [0, 1]:
        use = (g[:, i, grader] == -1) & (g[:, i + 1, grader] == 0)
        print("Grader alone", i, grader, use.sum(), np.nanmean(w[use, i, i + 1], 0))
print("Holm within, exact", holm(F1)[1].tolist())
assert np.allclose(100 * grades[9, 4], 100 * 78 / 563)
assert np.allclose(100 * grades[8, 4], 100 * 292 / 916)
assert (err.sum(), right.sum(), same.sum()) == (120, 53, 116)
assert np.all((v[items == "sqa-2592", 8, 9]) == 1)
assert (p[err, 8, 0] == 0.5).sum() == 1
assert np.array_equal(((v[err, 8, 9] == 1).all(2) & (p[err, 8] < 0.5)).sum(0), [81, 87])
