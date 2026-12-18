#!/usr/bin/env python3
"""Run the GeoRAG pipeline: the original notebook cells, in their original order.

The implementation lives in src/georag/*.py and scripts/{statistical_analysis,
reproduce_tables,reproduce_figures,export_results}.py, split by function but
otherwise VERBATIM from georag_v5_pipeline_geotag.py. Because the cells share
one namespace (as in the notebook), this runner executes them one by one in
the order listed in src/georag/cell_order.json. Tracebacks show the line
numbers of the original file. This file is the only new code.

Usage (on the lab machine)
    conda activate georag
    cd ~/GeoRAG-CA
    python scripts/run_experiments.py                  # all cells 0 -> 37
    python scripts/run_experiments.py --to 19          # stop after the experiments
    python scripts/run_experiments.py --list           # show cells and files

After a crash, run the same command again from the start: every system that
already finished is restored from checkpoints/results (Cell 15R), so only
the encodings (a few minutes) and the unfinished system are recomputed.

Dataset: --dataset v1.1 (default; the public GitHub release, checksum-verified,
downloaded if missing) or --dataset june (October-2026 run). The original Cell 3
reads a 'Monument' column, so for v1.1 the runner writes a copy with only the
header 'Landmark' renamed to 'Monument'. The pipeline code itself is unchanged.

Working folder: $GEORAG_HOME (default ~/georag). The dataset is placed there
(the original code looks for GEOQUERYCA*.csv in the current folder), outputs
go to $GEORAG_HOME/GeoRAG_v5_outputs and per-system results to
$GEORAG_HOME/checkpoints/results (read by the scripts in scripts/posthoc/).
Results already present in checkpoints/results are RESTORED, not recomputed
(original Cell 15R behaviour) - move them away for a fresh run.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = ROOT / "src" / "georag" / "cell_order.json"
DATA = ROOT / "data" / "GeoQueryCA"
DATASETS = {
    # GeoQueryCA v1.1 (public GitHub release). Its entity column is 'Landmark';
    # the original Cell 3 reads 'Monument', so the runner writes a copy with only
    # that header renamed: GEOQUERYCA_DATASET_v1.1_pipeline.csv.
    "v1.1": dict(src=DATA / "GEOQUERYCA_DATASET_v1.1.csv",
                 sha256="3fe343de307bba19107a42d4aafea6e143acf49d88fda864194647f6aea8a4cf",
                 url=("https://raw.githubusercontent.com/Geotagging-Research/GeoQueryCA/"
                      "main/GEOQUERYCA_DATASET_v1.1.csv"),
                 out="GEOQUERYCA_DATASET_v1.1_pipeline.csv"),
    # The June file used for the October-2026 manuscript results.
    "june": dict(src=DATA / "GEOQUERYCA_DATASET_JUNE_FINAL.csv",
                 sha256="be2ad5b3a86e9cd35c88d39fcd95d0e7cb23880cdd9d61b498857ca30ab0f3d9",
                 url=None, out="GEOQUERYCA_DATASET_JUNE_FINAL.csv"),
}


def sha256_of(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_dataset(name: str, home: Path) -> Path:
    """Put exactly one GEOQUERYCA*.csv into the working folder (Cell 3 takes
    the first one it finds) and return its path."""
    d = DATASETS[name]
    src = d["src"]
    if not src.exists() and d["url"]:
        import urllib.request
        print(f"Downloading {src.name} from GitHub ...")
        urllib.request.urlretrieve(d["url"], src)
    got = sha256_of(src)
    if got != d["sha256"]:
        sys.exit(f"{src} has sha256 {got[:16]}..., expected {d['sha256'][:16]}... "
                 f"(wrong or modified file)")
    target = home / d["out"]
    others = sorted(p.name for p in home.glob("GEOQUERYCA*.csv") if p.name != target.name)
    if others:
        sys.exit(f"{home} also contains {others}. The original Cell 3 uses the first "
                 f"GEOQUERYCA*.csv it finds, so keep only one: move the others, e.g.\n"
                 f"  mkdir -p {home}/old_datasets && mv {home}/{others[0]} {home}/old_datasets/")
    with open(src, encoding="utf-8-sig") as f:
        header, rest = f.readline(), f.read()
    if name == "v1.1":
        cols = header.rstrip("\r\n").split(",")
        if cols[0] != "Landmark":
            sys.exit(f"unexpected first column in {src.name}: {cols[0]!r}")
        header = ",".join(["Monument"] + cols[1:]) + "\n"
    text = header + rest
    if not target.exists() or target.read_text(encoding="utf-8-sig") != text:
        target.write_text(text, encoding="utf-8")
    print(f"Dataset: {name} -> {target.name} (source sha256 {got[:12]}... OK)")
    return target
MARK = re.compile(r"^#@@ CELL (\w+) @@ original lines (\d+)-(\d+)\n", re.M)


def load_cells() -> list[dict]:
    order = json.loads(ORDER.read_text())
    code = {}
    for f in {c["file"] for c in order}:
        text = (ROOT / f).read_text(encoding="utf-8")
        marks = list(MARK.finditer(text))
        for k, m in enumerate(marks):
            end = marks[k + 1].start() - 1 if k + 1 < len(marks) else len(text)
            code[m.group(1)] = text[m.end():end]
    for c in order:
        c["code"] = code[c["cell"]]
    return order


def cell_index(order, name):
    for i, c in enumerate(order):
        if c["cell"] == name:
            return i
    sys.exit(f"unknown cell {name!r}; use --list")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", default="header", help="first cell (e.g. 16)")
    ap.add_argument("--to", dest="stop", default="37", help="last cell (e.g. 19)")
    ap.add_argument("--dataset", choices=list(DATASETS), default="v1.1",
                    help="v1.1 = public GitHub release (default); june = file of the "
                         "October-2026 manuscript run")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--stop-on-error", action="store_true",
                    help="also stop on errors in the analysis cells (>= 20); "
                         "errors in cells 0-19 always stop the run")
    args = ap.parse_args(argv)

    order = load_cells()
    if args.list:
        for c in order:
            print(f"CELL {c['cell']:<6} lines {c['first_line']:>5}-{c['last_line']:<5} {c['file']}")
        return

    home = Path(os.environ.get("GEORAG_HOME", Path.home() / "georag")).expanduser()
    home.mkdir(parents=True, exist_ok=True)
    os.environ["GEORAG_HOME"] = str(home)
    os.environ.setdefault("MPLBACKEND", "Agg")      # plt.show() must not block in a script
    prepare_dataset(args.dataset, home)
    old = list((home / "checkpoints" / "results").glob("results_*.csv"))
    if old:
        print(f"NOTE: {len(old)} result files in {home}/checkpoints/results will be RESTORED, "
              f"not recomputed (Cell 15R). Move them away for a fresh run.")
    os.chdir(home)
    print(f"Working folder: {home}")

    i0, i1 = cell_index(order, args.start), cell_index(order, args.stop)
    ns = {"__name__": "__georag__"}
    failed = []
    for c in order[i0:i1 + 1]:
        label = f"CELL {c['cell']} ({c['file']})"
        print(f"\n>>> {label}  [{time.strftime('%H:%M:%S')}]", flush=True)
        src = "\n" * (c["first_line"] - 1) + c["code"]     # keep original line numbers
        try:
            exec(compile(src, "georag_v5_pipeline_geotag.py", "exec"), ns)
        except SystemExit as e:                             # Cell 18 per-mode split
            print(f"{label} requested stop ({e}).")
            break
        except Exception:
            traceback.print_exc()
            failed.append(c["cell"])
            analysis = cell_index(order, c["cell"]) >= cell_index(order, "20")
            if args.stop_on_error or not analysis:
                sys.exit(f"\nStopped at {label}. Fix the cause and run the same command "
                         f"again: finished systems are restored from checkpoints/results.")
            print(f"{label} failed; continuing with the next analysis cell.")
    print("\nDone." + (f" Cells with errors: {failed}" if failed else ""))


if __name__ == "__main__":
    main()
