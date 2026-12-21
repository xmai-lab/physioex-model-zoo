import json
from datetime import date

from physioex_zoo.runs import run_dir, write_run_json


def test_run_dir_name(tmp_path):
    folder = run_dir(tmp_path, 12, "baseline", date(2026, 11, 16))
    assert folder.name == "2026-11-16_12_baseline"


def test_run_json_contents(tmp_path):
    path = write_run_json(tmp_path / "run", {"seed": 3}, seed=3, issue=12)
    payload = json.loads(path.read_text())
    assert payload["issue"] == 12
    assert payload["seed"] == 3
    assert payload["config"] == {"seed": 3}
    assert "commit" in payload["git"]
