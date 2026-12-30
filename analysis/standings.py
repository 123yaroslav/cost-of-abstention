"""Compare four judging protocols on one balanced schedule of 500 matches."""

from collections import Counter
import csv, json, random
from pathlib import Path
import numpy as np

s = np.load("scores.npz")
c = np.load("controls.npz")
ix = c["subset"]
items = list(s["items"][ix])
assert items == sorted(items)
original = s["votes"][ix]
thinking = c["votes"][:, :, :, [2, 1], :]
assert original.shape == thinking.shape == (100, 10, 10, 2, 2)
systems = ["Gemma 4 26B", "Gemma 4 31B", "Qwen 3.8 27B", "Qwen 3.5 397B", "GLM 5.2"]
judges = ["DeepSeek", "Nemotron"]
names = ["original", "reasoning alone", "rule without key", "rule with key"]
rep = {
    x["item"]: x["replies"]
    for x in map(json.loads, Path("replies.jsonl").read_text().splitlines())
}
keys = sorted(s["items"])
random.Random("field_protocols:q100").shuffle(keys)
assert sorted(keys[:100]) == items


def schedule():
    subset = items.copy()
    rng = random.Random(2026122407)
    rng.shuffle(subset)
    pairs = []
    for block in range(12):
        ids = list(range(10))
        rng.shuffle(ids)
        rounds = []
        for i in range(9):
            rounds.append([tuple(sorted(z)) for z in zip(ids[:5], reversed(ids[5:]))])
            ids = [ids[0], ids[-1]] + ids[1:9]
        rng.shuffle(rounds)
        pairs.extend(rounds)
    ret = dict(zip(subset, pairs))
    counts = Counter(p for ps in ret.values() for p in ps)
    assert Counter(counts.values()) == Counter({11: 40, 12: 5})
    assert all(
        sorted(v for p in ps for v in p) == list(range(10)) for ps in ret.values()
    )
    return ret


def read(responses=True):
    scores = np.full((100, 10, 4, 2, 2), np.nan)
    eligible = np.zeros((100, 10), bool)
    missing = ties = 0
    expected = set()
    for q, ps in schedule().items():
        i = items.index(q)
        for x, y in ps:
            a, b = rep[q][x], rep[q][y]
            if not (a and b):
                missing += 1
                continue
            eligible[i, [x, y]] = True
            for z, other in [(x, y), (y, x)]:
                scores[i, z, 0] = original[i, z, other]
                scores[i, z, 1] = thinking[i, z, other]
            if a == b:
                assert np.all(scores[i, [x, y], :2] == 0.5)
                scores[i, [x, y], 2:] = 0.5
                ties += 1
            else:
                expected.add((q, x, y))
    assert len(expected) == 481 and missing + ties == 19
    print(
        "Scheduled 500. Unavailable, identical, contested:",
        missing,
        ties,
        len(expected),
    )
    if not responses:
        return scores[:, :, :2], eligible
    seen = set()
    with Path("draw-votes.csv").open() as stream:
        for r in csv.DictReader(stream):
            q = r["item"]
            i = items.index(q)
            x, y, o, j, k = [
                int(r[a]) for a in ["x", "y", "position_of_x", "judge", "key"]
            ]
            assert (q, x, y) in expected and {o, j, k} <= {0, 1}
            key = (i, x, y, o, j, k)
            assert key not in seen
            seen.add(key)
            assert r["letter"] in ["A", "B", ""]
            if r["letter"]:
                win = float(r["letter"] == "AB"[o])
                scores[i, x, 2 + k, j, o] = win
                scores[i, y, 2 + k, j, 1 - o] = 1 - win
    assert len(seen) == 3848
    for q, ps in schedule().items():
        i = items.index(q)
        for x, y in ps:
            assert np.allclose(
                scores[i, x], 1 - scores[i, y, :, :, ::-1], equal_nan=True
            )
    return scores, eligible


def mean(a):
    n = np.isfinite(a).sum(-1)
    return np.nansum(a, -1) / np.where(n, n, np.nan)


def estimates(scores, eligible):
    print(
        "Unreadable orders by protocol and judge",
        np.isnan(scores[eligible]).sum((0, 3)) // 2,
    )
    a = mean(scores)
    print("Both orders missing", np.isnan(a[eligible]).sum(0) // 2)
    draws = np.vstack(
        [
            np.ones(100),
            np.random.default_rng(2026122409).multinomial(
                100, np.full(100, 0.01), 10000
            ),
        ]
    )

    def avg(mat):
        flat = mat.reshape(100, -1)
        return ((draws @ np.nan_to_num(flat)) / (draws @ np.isfinite(flat))).reshape(
            -1, *mat.shape[1:]
        )

    wins = avg(a)
    ranks = 1 + np.sum(wins[:, None, :, :, :] > wins[:, :, None, :, :], axis=2)
    bounds = []
    for value in [0.0, 1.0]:
        u = np.where(
            eligible[:, :, None, None],
            np.nan_to_num(scores, nan=value).mean(-1),
            np.nan,
        )
        bounds.append(np.nanmean(u, axis=0))
    return wins, ranks, np.stack(bounds)


def stats(x, discrete=False):
    return [
        x[0],
        *np.quantile(
            x[1:],
            [0.025, 0.975],
            axis=0,
            method="inverted_cdf" if discrete else "linear",
        ),
    ]


def delta(x):
    return x[:, 1::2] - x[:, ::2]


def report():
    scores, eligible = read()
    wins, ranks, bounds = estimates(scores, eligible)
    # Show complete-case sensitivity on questions offering every relevant vote.
    with Path("standings.csv").open("w") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "model",
                "prompt",
                "protocol",
                "judge",
                "matches",
                "win_percent",
                "win_p025",
                "win_p975",
                "rank",
                "rank_p025",
                "rank_p975",
                "worst_win",
                "best_win",
            ]
        )
        for i in range(10):
            for h, name in enumerate(names):
                for j, judge in enumerate(judges):
                    w.writerow(
                        [
                            systems[i // 2],
                            ["direct", "cautious"][i % 2],
                            name,
                            judge,
                            np.isfinite(mean(scores[:, i, h, j])).sum(),
                            *stats(100 * wins[:, i, h, j]),
                            *stats(ranks[:, i, h, j], True),
                            *list(100 * bounds[:, i, h, j]),
                        ]
                    )
    gain = delta(wins) * 100
    with Path("standings-contrasts.csv").open("w") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "model",
                "judge",
                "contrast",
                "points",
                "p025",
                "p975",
                "min_if_missing",
                "max_if_missing",
                "complete_questions",
                "complete_points",
            ]
        )
        for i, model in enumerate(systems):
            for j, judge in enumerate(judges):
                low, high = 100 * (
                    bounds[:, 2 * i + 1, :, j] - bounds[::-1, 2 * i, :, j]
                )
                for a, b in [
                    (0, None),
                    (1, None),
                    (2, None),
                    (3, None),
                    (2, 0),
                    (2, 1),
                    (3, 2),
                    (3, 0),
                ]:
                    diff = gain[:, i, a, j]
                    l, h = low[a], high[a]
                    label = names[a]
                    views = scores[:, 2 * i : 2 * i + 2, :, j, :]
                    ok = np.isfinite(views[:, :, a]).all((1, 2))
                    c = views[:, 1, a].mean(1) - views[:, 0, a].mean(1)
                    if b is not None:
                        diff = diff - gain[:, i, b, j]
                        l, h = l - high[b], h - low[b]
                        label += " minus " + names[b]
                        ok &= np.isfinite(views[:, :, b]).all((1, 2))
                        c -= views[:, 1, b].mean(1) - views[:, 0, b].mean(1)
                    row = [
                        model,
                        judge,
                        label,
                        *stats(diff),
                        l,
                        h,
                        ok.sum(),
                        100 * c[ok].mean(),
                    ]
                    w.writerow(row)
                    if (a, b) in [(2, None), (3, None), (3, 2)] and i in (2, 4):
                        print(*row[:3], np.round(row[3:], 2))
    table = []
    for i in [4, 5, 8, 9, 0, 1, 2, 3, 6, 7]:
        fields = [systems[i // 2] if i % 2 == 0 else "", ["Direct", "Cautious"][i % 2]]
        for j in [0, 1]:
            for h in range(4):
                p, l, u = stats(ranks[:, i, h, j], True)
                fields.append(rf"\textbf{{{p}}} [{l}--{u}]" if l != u else str(p))
        table.append(" & ".join(fields) + r" \\")
        if i % 2 and i != 7:
            table.append(r"\addlinespace[2pt]")
    Path("standings-rows.tex").write_text("\n".join(table) + "\n")
    print("Sampled rank by system, protocols x judges", ranks[0])
    for name, data in zip(names, [original, thinking]):
        means = np.nanmean(mean(data), axis=(0, 2))
        print(
            "Full field on the 100 items",
            name,
            100 * means,
            1 + (means[None] > means[:, None]).sum(1),
        )


if __name__ == "__main__":
    report()
