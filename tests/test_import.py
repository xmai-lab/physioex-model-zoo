from importlib.metadata import entry_points, version

import pytest

import physioex_zoo
from physioex_zoo import cli


def test_import_and_version():
    assert physioex_zoo.__version__ == "1.0.0"
    assert version("physioex-zoo") == physioex_zoo.__version__


@pytest.mark.parametrize(
    ("group", "target"),
    [
        ("physioex.models", "physioex_zoo.registry:entries"),
        ("physioex.lrp_adapters", "physioex_zoo.lrp:register"),
        ("console_scripts", "physioex_zoo.cli:main"),
    ],
)
def test_entry_points_visible(group, target):
    found = [ep for ep in entry_points(group=group) if ep.value == target]
    assert len(found) == 1, f"{target} not registered in {group}"
    assert callable(found[0].load())


def test_stubs():
    from physioex_zoo.lrp import register
    from physioex_zoo.registry import entries

    assert len(entries()) == 44 + 9  # members + fm/<name>
    assert register() is None


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert physioex_zoo.__version__ in capsys.readouterr().out


def test_physioex_importable():
    import physioex  # noqa: F401


def test_foundation_failure_keeps_members(monkeypatch):
    import sys

    from physioex_zoo.registry import entries

    monkeypatch.setitem(sys.modules, "physioex_zoo.foundation.registry", None)  # import fails
    with pytest.warns(RuntimeWarning, match="foundation entries skipped"):
        e = entries()
    assert len(e) == 44 and not any(k.startswith("fm/") for k in e)


def test_fm_resolves_through_plugin():
    from physioex.models.registry import refresh, resolve

    refresh()
    plugin, entry = resolve("zoo/fm/cbramod")
    assert plugin == "zoo" and entry.name == "fm/cbramod"
    assert entry.input_spec.cache_profile == "eeg_multi"
