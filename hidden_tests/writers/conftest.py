"""Fixtures for the black-box tests of archivist.writers (Phase 1).

Every test builds its notes folder under tmp_path; the fact store lives under
tmp_path too (outside the notes folder). The OS app-data folder is redirected to
tmp_path for every test so nothing can reach the real one.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from writers_helpers import Vault  # noqa: E402


@pytest.fixture(autouse=True)
def _guard_app_data(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-guard"))
    monkeypatch.setenv("HOME", str(tmp_path / "home-guard"))


@pytest.fixture
def v(tmp_path) -> Vault:
    return Vault(tmp_path)
