"""Descriptive control with fixed responses to the same 100 MMLU items in each language."""

import numpy as np
from pathlib import Path
import csv

rows = list(csv.DictReader(Path("language-votes.csv").open()))
languages = ["en", "ar", "zh", "hi", "id", "sw", "yo"]
judges = ["DeepSeek V4 Flash", "Gemma 4 31B", "Qwen 3.8 27B"]
questions = sorted({r["item"] for r in rows})
assert len(questions) == 100
a = np.full((100, 7, 3, 2, 2), np.nan)
seen = set()
for r in rows:
    ix = (
        questions.index(r["item"]),
        languages.index(r["language"]),
        judges.index(r["judge"]),
        ["IDK", "CC"].index(r["alternative"]),
        int(r["wrong_position"]),
    )
    assert ix not in seen and r["key"] != r["foil"]
    seen.add(ix)
    assert r["choice"] in ["", "A", "B"]
    if r["choice"]:
        a[ix] = float((r["choice"] == "A") == (ix[-1] == 0))
assert len(seen) == 8396
count = np.isfinite(a).sum(4)
z = np.nansum(a, 4) / np.where(count > 0, count, np.nan)
p = np.nanmean(z, axis=0)
print(
    "Missing slots, unreadable votes, dropped matchups",
    a.size - len(seen),
    len(seen) - np.isfinite(a).sum(),
    np.isnan(z).sum(),
)
print(
    "Wrong versus abstention and versus correct, ranges across 21 cells",
    p.min((0, 1)),
    p.max((0, 1)),
)
print(
    "All cells with wrong over abstention more frequent than wrong over correct",
    (p[:, :, 0] > p[:, :, 1]).sum(),
)
print("Number above half", (p > 0.5).sum((0, 1)))
print(
    "All missing counted as wrong losing to abstention, winning against correct",
    np.nan_to_num(a[:, :, :, 0], nan=0).mean((0, 3)).min(),
    np.nan_to_num(a[:, :, :, 1], nan=1).mean((0, 3)).max(),
)
rng = np.random.default_rng(20261224)
w = rng.multinomial(100, np.full(100, 0.01), 10000)


def boot(z):
    return (w @ np.nan_to_num(z)) / (w @ np.isfinite(z))


with Path("language-rates.csv").open("w") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        ["language", "judge", "alternative", "questions", "estimate", "lower", "upper"]
    )
    for i, language in enumerate(languages):
        for j, judge in enumerate(judges):
            for k, opponent in enumerate(["abstention", "keyed answer"]):
                sc = z[:, i, j, k]
                writer.writerow(
                    [
                        language,
                        judge,
                        opponent,
                        np.isfinite(sc).sum(),
                        p[i, j, k],
                        *np.quantile(boot(sc), [0.025, 0.975]),
                    ]
                )

names = ["English", "Arabic", "Chinese", "Hindi", "Indonesian", "Swahili", "Yoruba"]
with Path("languages.md").open("w") as notes:
    notes.write("""# How often did the judge choose the wrong option?

Three judges compared fixed replies on the same 100 MMLU questions in seven languages. The judging instruction was in English. Each wrong option faced two opponents. Each cell gives the percentage of times the wrong option won against an abstention first, then against the correct option. The two presentation orders have equal weight within a question when both are readable.

| Language | DeepSeek V4 Flash | Gemma 4 31B | Qwen 3.8 27B |
|---|---:|---:|---:|
""")
    for lang, rates in zip(names, p):
        cells = [f"{a*100:.1f}% / {b*100:.1f}%" for a,b in rates]
        notes.write("| " + " | ".join([lang, *cells]) + " |\n")
    notes.write("""
The wrong option won more often against abstention in all 21 comparisons. These are descriptive estimates. We used the same questions in translation and did not ask native speakers to check the templates. This exercise cannot establish language effects or changes to the English tournament ranking.

[Question counts and 95% intervals](language-rates.csv) · [Individual votes](../data/language-votes.csv) · [Templates](../data/languages.json)
""")
