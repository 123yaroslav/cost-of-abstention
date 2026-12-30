"""Generate the displayed seven-condition table from the stored votes."""

from cross import np, Path, estimate, labels, a
from contextlib import redirect_stdout
import io

with redirect_stdout(io.StringIO()):
    from reason import x as think
    from transfer import x as qwen, labels as qlabels


def row(name, key, rule, effort, cap, grade, verdict):
    parts = [name, key, rule, effort, cap]
    for r in [-1, 1]:
        z = 100 * np.nanmean(estimate(verdict[grade == r]), axis=0)
        parts.extend([f"{y:.1f}" if y not in [0.0, 100.0] else str(int(y)) for y in z])
    return " & ".join(parts) + r" \\"


rows = []
for k in range(1, 5):
    rows.append(
        row(
            "GLM 5.2" if k == 1 else "",
            "Yes" if k > 2 else "No",
            "Rule" if k % 2 == 0 else "Overall",
            "Off",
            "16",
            labels,
            a[:, :, :, k],
        )
    )
rows.append(row("", "Yes", "Rule", "On", "4,000", labels, think))
rows.append(r"\addlinespace[2pt]")
for k in range(2):
    rows.append(
        row(
            "Qwen 3.8 27B" if k == 0 else "",
            "Yes",
            "Rule",
            ["Off", "On"][k],
            "4,000",
            qlabels,
            qwen[:, :, :, k],
        )
    )
Path("judge-rows.tex").write_text("\n".join(rows) + "\n")
