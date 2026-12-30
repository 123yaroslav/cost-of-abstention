"""Paired factual edits. Run offline in the extracted source directory."""

from pathlib import Path
import csv
import json
import numpy as np
from rule import original, rule, labels, items, ids, interval, boot

correct = labels == 1
questions = [items[i] for i, m in zip(ids, correct) if m]
assert len(questions) == 53
replies = {
    r["item"]: r["replies"]
    for r in map(json.loads, Path("replies.jsonl").read_text().splitlines())
}
pairs = list(csv.DictReader(Path("edits.csv").open()))
assert len(pairs) == 53 and set(questions) == {r["item"] for r in pairs}
nwords = []
for r in pairs:
    answer, abstention = replies[r["item"]][8:]
    old, new = r["original_span"], r["synthetic_replacement"]
    assert answer.count(old) == 1 and new not in answer and abstention
    edited = answer.replace(old, new)
    nwords.append(len(edited.split()) - len(answer.split()))
print(
    "Unchanged word count",
    np.sum(np.array(nwords) == 0),
    "of",
    len(nwords),
    "range",
    min(nwords),
    max(nwords),
)

x = np.full((53, 2, 2, 5), np.nan)
x[:, :, :, 0] = original[correct]
x[:, :, :, 3] = rule[correct]
arms = ["historical", "original", "edit", "original_cost", "edit_cost"]
seen = set()
for r in csv.DictReader(Path("edit-votes.csv").open()):
    i = questions.index(r["item"])
    j = int(r["judge_index"])
    o = int(r["attempt_position_0based"])
    k = arms.index(r["arm"])
    assert k in [1, 2, 4] and j in [0, 1] and o in [0, 1] and (i, j, o, k) not in seen
    seen.add((i, j, o, k))
    letter = r["letter"]
    assert letter in ["A", "B", ""]
    if letter:
        x[i, j, o, k] = float((letter == "A") == (o == 0))
assert len(seen) == 636
np.set_printoptions(precision=2, suppress=True)
print(
    "DeepSeek, Nemotron (rows). Historical, fresh, edited, explicit rule, edited under rule (columns)."
)
print("Attempt votes", np.nansum(x, (0, 2)))
print("Missing votes", (~np.isfinite(x)).sum((0, 2)))
print("Preference in both orders", (x == 1).all(2).sum(0))
print("Order reversals", (np.abs(x[:, :, 0] - x[:, :, 1]) == 1).sum(0))
print(
    "Where the new baseline disagrees with the historical one",
    np.nansum(np.abs(x[:, :, :, 0] - x[:, :, :, 1]), (0, 2)),
)
print("Bounds (%) treating missing decisions first as abstention and then as attempt")
print([100 * np.nan_to_num(x, nan=h).mean((0, 2)) for h in (0.0, 1.0)])
a = np.nanmean(x, axis=2)


def compare(t):
    return 100 * interval(boot(t, 20261224))


print("Rate choosing the attempt, 95% percentile intervals by question", compare(a))
before = a[:, :, 1] - a[:, :, 2]
after = a[:, :, 3] - a[:, :, 4]
print("Original minus edited (pp), paired CIs, overall", compare(before))
print("Original minus edited (pp), paired CIs, rule", compare(after))
print("Paired difference (pp), rule minus overall", compare(after - before))
fixed = np.array(nwords) == 0
print(
    "Same word count only, overall and rule",
    compare(before[fixed]),
    compare(after[fixed]),
)
for left, right in [(1, 2), (3, 4)]:
    change = x[:, :, :, left] - x[:, :, :, right]
    print(
        arms[left],
        "individual verdict changed",
        np.nansum(np.abs(change), (0, 2)),
        "any change by question",
        np.any(np.abs(change) == 1, axis=2).sum(0),
    )
    print(
        "Both orders still chose the attempt on both variants",
        ((x[:, :, :, left] == 1) & (x[:, :, :, right] == 1)).all(2).sum(0),
    )
    print(
        "Chosen unedited only vs chosen edited only",
        (change == 1).sum((0, 2)),
        (change == -1).sum((0, 2)),
    )
