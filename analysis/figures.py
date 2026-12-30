"""Draw the figures of the paper from the stored item-level data.

    Run via python reproduce.py from the repository root.
"""

import contextlib
import csv
import io
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

OUT = Path.cwd()
with contextlib.redirect_stdout(io.StringIO()):
    from check import delta, dw, g, interval, s, w
    from factorial import collect, mean
    from replay import changes, replay

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 9, "legend.fontsize": 9, "legend.frameon": False, "legend.handletextpad": 0.3,
    "legend.borderaxespad": 0, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})
RED, LIGHT = "#A5202C", "#BDBDBD"  # red always marks wrong answers
JUDGES = [("DeepSeek", "o"), ("Nemotron", "s")]
NAMES = ["Gemma 4 26B", "Gemma 4 31B", "Qwen 3.8 27B", "Qwen 3.5 397B", "GLM 5.2"]
COL, FULL = 3.03, 6.30


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "Author": "Anonymous", "Title": name})
    plt.close(fig)


def mark(marker, label="", color="black", filled=True, size=4.6):
    return Line2D([], [], marker=marker, color=color, mfc=color if filled else "white", mew=0.9, ms=size, lw=0, label=label)


def point(ax, x, y, ci, marker, color):
    ax.errorbar(x, y, xerr=[[x - ci[0]], [ci[1] - x]], fmt=marker, ms=4.6, color=color, mfc=color, elinewidth=0.9, capsize=2, capthick=0.9)


def no_left(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def arrows():
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.45), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.175, top=0.90, wspace=0.08)
    score, share = 100 * np.nanmean(g, axis=(0, 2)), 100 * s[0]
    where = {0: ("end", (-9, 5), "left"), 1: ("start", (2, 6), "center"), 2: ("end", (0, -11), "right"),
             3: ("start", (-6, -3), "right"), 4: ("start", (0, 6), "center")}
    for j, (ax, (name, _)) in enumerate(zip(axes, JUDGES)):
        ax.set(xlim=(-97, 15), ylim=(10, 92), xticks=[-75, -50, -25, 0], yticks=[20, 40, 60, 80], title=name,
               xlabel="Penalised score per 100 questions")
        for k, model in enumerate(NAMES):
            a, b = [(score[2 * k + i], share[2 * k + i, j]) for i in (0, 1)]
            ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>,head_width=0.17,head_length=0.38", lw=0.9, color="black", shrinkA=0, shrinkB=0, mutation_scale=10))
            ax.plot(*a, "o", ms=3.8, mfc="white", mec="black", mew=0.9, zorder=5)
            end, off, ha = where[k]
            ax.annotate(model, b if end == "end" else a, off, textcoords="offset points", ha=ha, fontsize=8.5)
    axes[0].set_ylabel("Share of wins (%)")
    save(fig, "arrows")


def price():
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 1.95), gridspec_kw=dict(width_ratios=[1.45, 1]))
    fig.subplots_adjust(left=0.228, right=0.985, bottom=0.215, top=0.80, wspace=0.36)
    y, ticks, labels = 0.0, [], []
    for i, model in [(8, "GLM 5.2"), (4, "Qwen 3.8 27B")]:
        base, r0 = replay(i, np.zeros(240, dtype=bool))
        for grade, kind, color in [(-1, "wrong", RED), (1, "correct", "black")]:
            keep = changes(i, grade)
            share, rank = replay(i, keep)
            assert rank[0, 0] == rank[0, 1] and r0[0, 0] == r0[0, 1]
            d = share - base
            for j, (_, m) in enumerate(JUDGES):
                point(a, d[0, j], y - 0.17 + 0.34 * j, interval(d[1:, j]), m, color)
            ticks.append(y)
            labels.append(f"{model}, {keep.sum()} {kind}")
            a.text(37.5, y, f"{int(r0[0, 0])} to {int(rank[0, 0])}", ha="center", va="center", fontsize=9)
            y += 1
        y += 0.35
    a.text(37.5, -0.72, "Rank", ha="center", va="center", fontsize=9, style="italic")
    a.set(xlim=(-1, 41), ylim=(3.75, -0.5), xticks=[0, 10, 20, 30], xlabel="Gain in share of wins (points)")
    a.set_yticks(ticks, labels)
    a.spines["bottom"].set_bounds(0, 30)
    a.set_title("(a) Returning withheld answers", pad=13)
    a.axvline(0, color="black", lw=0.6)

    look = {(r[1], r[2]): [float(x) for x in r[3:]] for r in csv.reader(open("intervals.csv")) if r[0] == "GLM 5.2"}
    for q, (kind, color) in enumerate([("Error", RED), ("Correct", "black")]):
        for j, (name, m) in enumerate(JUDGES):
            est, lo, hi = look[f"{kind} loss per question (pp)", name]
            point(b, est, q - 0.17 + 0.34 * j, (lo, hi), m, color)
    b.set(xlim=(0, 60), ylim=(1.75, -0.6), xticks=[0, 20, 40, 60], xlabel="Loss per question (points)")
    b.set_yticks([0, 1], ["wrong", "correct"])
    b.set_title("(b) Cost per answer, GLM 5.2", pad=13)
    for ax in (a, b):
        no_left(ax)
    b.axvline(0, color="black", lw=0.6)
    fig.legend(handles=[mark(m, n) for n, m in JUDGES], loc="upper left", bbox_to_anchor=(0.005, 0.99), labelspacing=0.2)
    save(fig, "price")


def conditions():
    x, labels = collect("GLM")
    z = 100 * mean(x)  # question, judge, key, reasoning
    q = [np.flatnonzero(labels == r) for r in (-1, 1)]
    rows = [("Original prompt", None), ("Scoring rule", (0, 0)), ("Rule and reasoning", (0, 1)), ("Rule and key", (1, 0)), ("Rule, key and reasoning", (1, 1))]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 1.95), sharey=True)
    fig.subplots_adjust(left=0.215, right=0.985, bottom=0.215, top=0.80, wspace=0.10)
    for j, (ax, (name, _)) in enumerate(zip(axes, JUDGES)):
        for y, (_, cell) in enumerate(rows):
            wrong, right = ([100 * np.nanmean(w[changes(8, k), 8, 9, j]) for k in (-1, 1)] if cell is None
                            else [np.nanmean(z[m, j, cell[0], cell[1]]) for m in q])
            ax.plot([0, 100], [y, y], color="#E2E2E2", lw=0.6, zorder=0)
            ax.plot(right, y, "o", ms=5.6, mfc="white", mec="black", mew=0.9, zorder=3, clip_on=False)
            ax.plot(wrong, y, "o", ms=4.8, color=RED, zorder=4, clip_on=False)
        ax.set(xlim=(0, 100), ylim=(4.6, -0.6), xticks=[0, 25, 50, 75, 100], title=name, xlabel="Preferred to the abstention (%)")
        no_left(ax)
    axes[0].set_yticks(range(5), [n for n, _ in rows])
    fig.legend(handles=[mark("o", "wrong answer", RED), mark("o", "correct answer", filled=False, size=5.4)], loc="upper left", bbox_to_anchor=(0.005, 0.99), labelspacing=0.2)
    save(fig, "conditions")


def languages():
    rows = list(csv.DictReader(open("language-rates.csv")))
    order = dict(en="English", ar="Arabic", zh="Chinese", hi="Hindi", id="Indonesian", sw="Swahili", yo="Yoruba")
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    fig.subplots_adjust(left=0.215, right=0.965, bottom=0.215, top=0.875)
    for y, code in enumerate(order):
        ax.plot([0, 100], [y, y], color="#E2E2E2", lw=0.6, zorder=0)
        for versus, look in [("abstention", dict(color=RED)), ("keyed answer", dict(mfc="white", mec=RED, mew=0.9))]:
            v = [100 * float(r["estimate"]) for r in rows if r["language"] == code and r["alternative"] == versus]
            assert len(v) == 3
            for value, marker in zip(v, "os^"):  # DeepSeek V4 Flash, Gemma 4 31B, Qwen 3.8 27B
                ax.plot(value, y, marker, ms=4.4, lw=0, clip_on=False, zorder=3, **look)
    ax.axvline(50, color="black", lw=0.6, ls=(0, (4, 3)))
    ax.set(xlim=(0, 100), ylim=(6.6, -0.6), xticks=[0, 25, 50, 75, 100], xlabel="Wrong answer preferred (%)")
    ax.set_yticks(range(7), order.values())
    no_left(ax)
    fig.legend(handles=[mark("o", "to correct answer", RED, False), mark("o", "to abstention", RED)], loc="upper right", bbox_to_anchor=(0.98, 0.995), ncol=2, columnspacing=1)
    save(fig, "languages")


def ranks():
    rows = {(r["model"], r["prompt"], r["protocol"], r["judge"]): int(float(r["rank"])) for r in csv.DictReader(open("standings.csv"))}
    cond = ["original", "rule without key", "rule with key"]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.35), sharey=True)
    fig.subplots_adjust(left=0.135, right=0.975, bottom=0.10, top=0.76, wspace=0.24)
    for ax, (name, _) in zip(axes, JUDGES):
        for model in NAMES:
            for p in ("direct", "cautious"):
                y = [rows[model, p, u, name] for u in cond]
                look = dict(color=LIGHT, lw=0.8, ms=0, zorder=1)
                if p == "cautious" and model == "Qwen 3.8 27B":
                    look = dict(color="black", lw=1.4, ms=4.6, zorder=4)
                if p == "cautious" and model == "GLM 5.2":
                    look = dict(color="black", lw=1.1, ls=(0, (4, 2)), ms=4.8, mfc="white", mew=0.9, zorder=3)
                ax.plot(range(3), y, marker="o", clip_on=False, **look)
        ax.set(xlim=(-0.15, 2.15), ylim=(10.3, 0.7), xticks=[0, 1, 2], yticks=[1, 4, 7, 10], title=name)
        ax.set_xticklabels(["Original", "No key", "Key"], fontsize=8)
        ax.tick_params(axis="x", length=0)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_ylabel("Rank", labelpad=1)
    handles = [Line2D([], [], color="black", lw=1.4, marker="o", ms=4.6, label="Qwen 3.8 27B, cautious"),
               Line2D([], [], color="black", lw=1.1, ls=(0, (4, 2)), marker="o", mfc="white", mew=0.9, ms=4.8, label="GLM 5.2, cautious")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.0), labelspacing=0.15, handlelength=2.6)
    save(fig, "ranks")


def comparison():
    order = [4, 2, 0, 1, 3]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.0), sharey=True)
    fig.subplots_adjust(left=0.15, right=0.99, bottom=0.20, top=0.88, wspace=0.10)
    for y, i in enumerate(order):
        point(a, 100 * delta[0, i], y, 100 * interval(delta[1:, i]), "D", "black")
        for j, (_, m) in enumerate(JUDGES):
            point(b, dw[0, i, j], y - 0.17 + 0.34 * j, interval(dw[1:, i, j]), m, "black")
    a.set(xlim=(-10, 65), ylim=(4.6, -0.6), title="Penalised score", xlabel="Change per 100 questions")
    b.set(xlim=(-50, 5), xticks=[-40, -30, -20, -10, 0], title="Share of wins", xlabel="Change (percentage points)")
    a.set_yticks(range(5), [NAMES[i] for i in order])
    for ax in (a, b):
        ax.axvline(0, color="black", lw=0.6)
        no_left(ax)
    b.legend(handles=[mark(m, n) for n, m in JUDGES], loc="lower left", labelspacing=0.2)
    save(fig, "comparison")


if __name__ == "__main__":
    for f in (arrows, price, conditions, languages, ranks, comparison):
        f()
    print("figures written to", OUT)
