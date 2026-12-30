"""Recompute the paper's tables and plots offline from recorded observations."""

import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
TASKS = (
    "check robustness controls earlier rule audit balance fields verification edits "
    "cross replay duel reason sequence format_check transfer factorial baseline "
    "standings triage languages judge_table tables reanalysis figures"
).split()
PLOTS = ("arrows", "price", "languages", "conditions", "ranks", "comparison")
TABLES = (
    "answers-rows", "withheld-rows", "breakeven-rows", "results",
    "switches", "factorial-rows", "standings-rows",
)


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check_results(work):
    replay = rows(work / "replay.csv")
    ranks = rows(work / "standings.csv")
    assert len(replay) == 8 and len(ranks) == 80
    for judge in ("DeepSeek", "Nemotron"):
        qwen = [r for r in replay if r["judge"] == judge and r["model"] == "Qwen 3.8 27B"]
        assert {(r["restored_count"], r["old_rank"], r["new_rank"]) for r in qwen} == {
            ("118", "9", "7"), ("2", "9", "9")
        }
        order = {
            r["protocol"]: int(r["rank"]) for r in ranks
            if r["model"] == "Qwen 3.8 27B" and r["judge"] == judge and r["prompt"] == "cautious"
        }
        assert order["rule without key"] == 9 and order["rule with key"] == 5
    for name in PLOTS:
        assert (work / f"{name}.pdf").read_bytes().startswith(b"%PDF-")
    for name, count in zip(TABLES, (10, 4, 4, 10, 5, 10, 10), strict=True):
        lines = (work / f"{name}.tex").read_text(encoding="utf-8").splitlines()
        assert sum("&" in line for line in lines) == count, name


def main():
    target = ROOT / "results"
    if target.exists():
        raise SystemExit("Move results/ to a new name before rerunning.")
    if not __debug__:
        raise SystemExit("Run without -O so the checks remain active.")
    inputs = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        work = Path(temp)
        for name, digest in inputs.items():
            raw = (ROOT / "data" / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise SystemExit(f"Input mismatch in {name}")
            (work / name).write_bytes(raw)
        print(f"Verified {len(inputs)} data files.", flush=True)
        for name in TASKS:
            shutil.copyfile(ROOT / "analysis" / f"{name}.py", work / f"{name}.py")
        initial = set(work.iterdir())
        logs = work / "logs"
        logs.mkdir()
        for name in TASKS:
            print("Running", name, flush=True)
            with (logs / f"{name}.txt").open("w", encoding="utf-8") as log:
                subprocess.run(
                    [sys.executable, "-B", "-X", "utf8", f"{name}.py"],
                    cwd=work, stdout=log, check=True,
                )
        check_results(work)
        target.mkdir()
        for item in set(work.iterdir()) - initial:
            if item.is_file() or item == logs:
                shutil.move(str(item), str(target / item.name))
    print("Checks passed. See results/ for six plots, seven data tables and analysis logs.")


if __name__ == "__main__":
    main()
