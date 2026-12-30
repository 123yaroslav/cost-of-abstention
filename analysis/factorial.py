"""Common-cap, explicit-price grid across the two judges and two sets of switches."""

import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
from rule import data, items, g, judges, boot, interval
from cross import a as historical

rows = list(csv.DictReader(Path("factorial-votes.csv").open()))
prior = {}
for model, fn in [("GLM", "reason-votes.csv"), ("Qwen", "transfer-votes.csv")]:
    with open(fn) as stream:
        for r in csv.DictReader(stream):
            o = int(r.get("original_position_0based", r.get("attempt_position_0based")))
            h = int(r.get("reasoning", "on") == "on")
            prior[model, r["item"], r["judge"], o, 1, h] = r["letter"]
assert len(prior) == 1652


def collect(model):
    pos = 8 if model == "GLM" else 4
    ids = np.flatnonzero(
        (g[:, pos, 0] == g[:, pos, 1])
        & (abs(g[:, pos, 0]) == 1)
        & (g[:, pos + 1] == 0).all(1)
    )
    qs = [items[i] for i in ids]
    labels = g[ids, pos, 0]
    x = np.full((len(ids), 2, 2, 2, 2), np.nan)
    seen = set()
    for r in rows:
        if r["model"] != model:
            continue
        i, j = qs.index(r["item"]), judges.index(r["judge"])
        o, k, h = map(int, [r["attempt_position_0based"], r["key"], r["reasoning"]])
        u = i, j, o, k, h
        assert u not in seen and all(z in (0, 1) for z in [o, k, h])
        seen.add(u)
        letter = r["letter"]
        original = model, r["item"], r["judge"], o, k, h
        if original in prior:
            assert prior[original] == letter and r["batch"] == "earlier"
        else:
            assert r["batch"] == "extension"
        assert letter in ["A", "B", ""]
        if letter:
            x[u] = float((letter == "A") == (o == 0))
    assert len(seen) == x.size
    return x, labels


def mean(a):
    n = np.isfinite(a).sum(2)
    return np.nansum(a, 2) / np.where(n, n, np.nan)


def stats(a):
    return 100 * interval(boot(a, 20261224))


def summarize():
    table = []
    values = []
    for model in ["GLM", "Qwen"]:
        x, labels = collect(model)
        print(model)
        # The first row uses the original tournament votes, before the rule.
        pos, name = (8, "GLM 5.2") if model == "GLM" else (4, "Qwen 3.8 27B")
        base = [name, "No", "Hidden", "Off"]
        for grade in (-1, 1):
            mask = (g[:, pos] == grade).all(1) & (g[:, pos + 1] == 0).all(1)
            raw = data["votes"][mask, pos, pos + 1]
            assert len(raw) == (labels == grade).sum()
            for j in range(2):
                valid = raw[:, j, :]
                if len(valid) == 2:
                    base.append(f"{int(np.nansum(valid))}/{np.isfinite(valid).sum()}")
                else:
                    rate = 100 * np.nanmean(np.nanmean(valid, axis=1))
                    base.append(f"{rate:.1f}".removesuffix(".0"))
        table.append(" & ".join(base) + r" \\")
        for k in [0, 1]:
            for h in [0, 1]:
                fields = [
                    "",
                    "Yes",
                    "Shown" if k else "Hidden",
                    "On" if h else "Off",
                ]
                for grade in [-1, 1]:
                    sub = x[labels == grade, :, :, k, h]
                    z = mean(sub)
                    print(
                        "grade/key/reason",
                        grade,
                        k,
                        h,
                        "n",
                        len(z),
                        "chosen",
                        np.nansum(sub, (0, 2)),
                        "missing",
                        np.isnan(sub).sum((0, 2)),
                        "flips",
                        (np.abs(sub[:, :, 0] - sub[:, :, 1]) == 1).sum(0),
                        "rate",
                        np.round(np.nanmean(z, 0) * 100, 2),
                    )
                    for j, judge in enumerate(judges):
                        a = sub[:, j, :]
                        n = len(a)
                        est = (
                            stats(z[:, j])
                            if n > 2
                            else (np.nanmean(z[:, j]) * 100, "", "")
                        )
                        fields.append(
                            str(
                                Decimal(str(round(float(est[0]), 8))).quantize(
                                    Decimal("0.1"), rounding=ROUND_HALF_UP
                                )
                            )
                            if est[0] not in [0, 100]
                            else f"{int(est[0])}"
                        )
                        if n == 2:
                            fields[-1] = f"{int(np.nansum(a))}/{np.isfinite(a).sum()}"
                        values.append(
                            [
                                model,
                                grade,
                                k,
                                h,
                                judge,
                                n,
                                np.isfinite(a).sum(),
                                np.nansum(a),
                                (abs(a[:, 0] - a[:, 1]) == 1).sum(),
                                *est,
                            ]
                        )
                table.append(" & ".join(fields) + r" \\")
        if model == "GLM":
            table.append(r"\addlinespace[2pt]")
        wrong = x[labels == -1]
        z = mean(wrong)
        lo, hi = [100 * np.nan_to_num(wrong, nan=t).mean(2) for t in (0.0, 1.0)]
        dl, dh = lo[:, :, :, 1] - hi[:, :, :, 0], hi[:, :, :, 1] - lo[:, :, :, 0]
        effects = z[:, :, :, 1] - z[:, :, :, 0]
        ok = np.isfinite(wrong).all((2, 3, 4))
        for t in [0, 1, 2]:
            name = ["hidden", "shown", "interaction"][t]
            diff = effects[:, :, t] if t < 2 else effects[:, :, 1] - effects[:, :, 0]
            l, h = (
                (dl[:, :, t], dh[:, :, t])
                if t < 2
                else (dl[:, :, 1] - dh[:, :, 0], dh[:, :, 1] - dl[:, :, 0])
            )
            stat = stats(diff)
            print(
                name,
                stat,
                "bounds",
                np.stack([l.mean(0), h.mean(0)]).T,
                "complete",
                ok.sum(0),
                stats(np.where(ok, diff, np.nan)),
            )
            for j, judge in enumerate(judges):
                values.append(
                    [
                        model,
                        -1,
                        name,
                        "on minus off",
                        judge,
                        np.isfinite(diff[:, j]).sum(),
                        "",
                        "",
                        "",
                        *stat[j],
                    ]
                )
        if model == "GLM":
            old = mean(historical[labels == -1])[:, :, [2, 4]]
            print("change due to cap, reasoning off, GLM", stats(z[:, :, :, 0] - old))
    Path("factorial-rows.tex").write_text("\n".join(table) + "\n")
    with Path("factorial-results.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "model",
                "grade",
                "key",
                "reasoning",
                "judge",
                "questions",
                "valid_ordered",
                "attempt_wins",
                "order_flips",
                "percent_or_pp",
                "p025",
                "p975",
            ]
        )
        writer.writerows(values)


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    summarize()
