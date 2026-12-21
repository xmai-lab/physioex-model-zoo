"""members.yaml is package data (it ships in the wheel) and agrees with its run.json files."""

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

from physioex_zoo import registry

ROOT = Path(__file__).resolve().parents[1]
CHECK = json.loads((ROOT / "tests" / "data" / "members_check.json").read_text())


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv to build the wheel")
def test_members_yaml_ships_in_wheel(tmp_path):
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path), str(ROOT)],
        check=True,
        capture_output=True,
    )
    (whl,) = tmp_path.glob("physioex_zoo-*.whl")
    with zipfile.ZipFile(whl) as z:
        assert "physioex_zoo/registry/__init__.py" in z.namelist()
        reg = yaml.safe_load(z.read("physioex_zoo/registry/members.yaml"))
    assert reg["members"] == registry.members()


def test_members_check_aggregate():
    """Committed result of `scripts/make_members.py --check` on the staged run.json files."""
    assert CHECK["members_mismatched"] == 0 and CHECK["mismatches"] == {}
    assert CHECK["members_yaml"] == CHECK["members_staged"] == len(registry.members()) == 44
    assert CHECK["per_trainset"] == {"mass": 23, "shhs": 21}
    assert {"epoch", "seq", "dropout", "seq_len", "points", "hook"} <= set(CHECK["fields"])


@pytest.mark.skipif(
    "ZOO_STAGING" not in os.environ, reason="set ZOO_STAGING to the staged upload to recheck"
)
def test_members_yaml_equals_run_json():
    r = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "make_members.py"),
            "--root",
            os.environ["ZOO_STAGING"],
            "--check",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr
