"""Post-hoc sensitivity to explicit positive zero and labelled score lines."""

import re
from sequence import (
    np,
    csv,
    Path,
    judges,
    ids,
    items,
    labels,
    interval,
    boot,
    arms,
    parse,
    results,
    stats,
    avg,
)


def flexible(text, arm):
    z = parse(text, arm)
    if z:
        return z
    normalized = re.sub(r"(?<!\S)\+0(?=\s|$)", "0", text)
    z = parse(normalized, arm)
    if z:
        return z
    if arm == "scores_first":
        m = re.fullmatch(
            r"A:\s*([+-]?[01]),?\s+B:\s*([+-]?[01]),?\s+(?:Winner:\s*)?([AB])",
            normalized.strip(),
        )
        if m:
            return (int(m[1]), int(m[2]), m[3])
    return None


s = results.copy()
for r in csv.DictReader(Path("sequence-votes.csv").open()):
    i = ids.index(items.index(r["item"]))
    j = judges.index(r["judge"])
    k = arms.index(r["format"])
    o = int(r["attempt_position_0based"])
    if np.isfinite(s[i, j, o, k, 0]):
        continue
    z = flexible(r["output"], arms[k])
    if z:
        s[i, j, o, k] = [(z[2] == "A") == (o == 0), z[o], z[1 - o]]
print(
    "Missing strict vs tolerant",
    np.isnan(results[..., 0]).sum(),
    np.isnan(s[..., 0]).sum(),
)
assert np.isnan(s[..., 0]).sum() == 1


def check(data, label, parser):
    subset = data[labels == label]
    x = subset[..., 0]
    sa, sb = subset[..., 1], subset[..., 2]
    tie = sa == sb
    inconsistent = ((sa < sb) & (x == 1)) | ((sa > sb) & (x == 0))

    def tally(x):
        return np.sum(x, (0, 2))

    valid = np.isfinite(x)
    print(parser, label, "attempt votes", tally(x == 1), "of", tally(valid))
    print("probabilities", stats(avg(x)))
    print("differences", stats(avg(x)[:, :, 1] - avg(x)[:, :, 0]))
    print("winner lower", tally(inconsistent), "unequal", tally(valid & ~tie))
    print("agreement with both grades", tally((sa == label) & (sb == 0)))
    lower = avg(np.where(valid, inconsistent.astype(float), np.nan))
    print("Lower-score win rate over all readable formats", stats(lower))
    print("Lower-score change", stats(lower[:, :, 1] - lower[:, :, 0]))
    print("reversals", tally((np.abs(x[:, :, 1] - x[:, :, 0]) == 1)[:, :, None, :]))
    print("Attempts chosen first, second", np.nansum(x, axis=0))
    print("All4 select attempt", ((x == 1).all((1, 2))).sum(0))
    print(
        "self reports exact score but still chose the wrong one",
        tally((sa == label) & (sb == 0) & inconsistent),
    )
    print("Questions where both orders valid", np.isfinite(x).all((2, 3)).sum(0))


for label in [-1, 1]:
    check(s, label, "tolerant")
