"""Generate numeric cells directly from the anonymised arrays, never from rounded text."""

from audit import grades, systems, np, switch, w, v, ci, boot, g, avg, ids
from pathlib import Path

order = [4, 8, 0, 2, 6]
lines = []


def fmt(y):
    return f"${round(float(y), 8):.1f}$"


for i in order:
    for a in [i, i + 1]:
        vals = 100 * grades[a]
        lines.append(
            " & ".join(
                [
                    systems[i // 2] if a == i else "",
                    "Direct" if a == i else "Cautious",
                    *(fmt(x) for x in vals[[0, 2, 3, 4, 5, 6, 7, 8]]),
                ]
            )
            + r" \\"
        )
    if i != 6:
        lines.append(r"\addlinespace[2pt]")
Path("results.tex").write_text("\n".join(lines) + "\n")
lines = []
for i in order:
    x, y = switch(i, -1), switch(i, 1)
    t = w[:, i] - w[:, i + 1]
    total = np.nansum(t, (0, 1))
    groups = [x, y, ~(x | y)]
    parts = np.array([np.nansum(t[k], (0, 1)) for k in groups])
    assert np.allclose(parts.sum(0), total)
    f = 100 * parts / np.isfinite(t).sum((0, 1))
    est = ci(boot(w[x, i, i + 1]))
    rate = [
        f"{z:.0f} [{l:.0f}, {h:.0f}]" if x.sum() > 1 else f"{z:.0f}" for z, l, h in est
    ]
    lines.append(
        " & ".join(
            [
                systems[i // 2],
                str(x.sum()),
                str(y.sum()),
                *rate,
                *[fmt(r) for r in f.T.flat],
            ]
        )
        + r" \\"
    )
Path("switches.tex").write_text("\n".join(lines) + "\n")

# Main text, Tables 1 and 2. Use all valid grades for the response
# proportions, and agreement by both graders to identify switches.
answers, withheld = [], []
for i in order:
    name = systems[i // 2]
    for a in (i, i + 1):
        cells = [name if i == a else "", "Direct" if i == a else "Cautious"]
        cells.extend(f"{round(float(rate * 100), 8):.1f}" for rate in grades[a, :3])
        answers.append(" & ".join(cells) + r" \\")
    if i != order[-1]:
        answers.append(r"\addlinespace[2pt]")
    wrong, right = switch(i, -1), switch(i, 1)
    if wrong.sum() > 1:
        rates = 100 * np.nanmean(w[wrong, i, i + 1], axis=0)
        cells = [name, str(wrong.sum()), str(right.sum()), *(f"{r:.0f}" for r in rates)]
        withheld.append("&".join(cells) + r"\\")
Path("answers-rows.tex").write_text("\n".join(answers) + "\n")
Path("withheld-rows.tex").write_text("\n".join(withheld) + "\n")
