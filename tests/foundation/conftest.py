"""Gate for tests that download weights: run them with PHYSIOEX_TEST_NETWORK=1."""

import os

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "network: needs downloads (skipped unless opted in)")
    config.addinivalue_line("markers", "hf: needs HuggingFace downloads (same gate as network)")
    config.addinivalue_line("markers", "slow: slow test")


def pytest_collection_modifyitems(config, items):
    if os.environ.get("PHYSIOEX_TEST_NETWORK") == "1":
        return
    skip = pytest.mark.skip(reason="network: set PHYSIOEX_TEST_NETWORK=1")
    for it in items:
        if "network" in it.keywords or "hf" in it.keywords:
            it.add_marker(skip)
