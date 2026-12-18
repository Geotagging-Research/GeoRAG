"""The split files contain the original notebook export, unchanged."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_experiments import load_cells  # noqa: E402

ORIGINAL = ROOT / "legacy" / "original_scripts" / "georag_v5_pipeline_geotag.py"


def test_cells_reassemble_to_original_exactly():
    cells = load_cells()
    assert "".join(c["code"] for c in cells) == ORIGINAL.read_text(encoding="utf-8")


def test_every_original_line_is_used_once():
    cells = load_cells()
    spans = [(c["first_line"], c["last_line"]) for c in cells]
    assert spans[0][0] == 1
    for (a, b), (c, d) in zip(spans, spans[1:]):
        assert c == b + 1
    assert spans[-1][1] == len(ORIGINAL.read_text(encoding="utf-8").splitlines())


def test_each_cell_compiles():
    for c in load_cells():
        compile("\n" * (c["first_line"] - 1) + c["code"], ORIGINAL.name, "exec")


def test_manifest_files_exist():
    order = json.loads((ROOT / "src" / "georag" / "cell_order.json").read_text())
    assert all((ROOT / c["file"]).exists() for c in order)
