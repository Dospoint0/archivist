"""Fixtures for the black-box tests of D58 correction reconciliation (Writers phase 2 + Engine).

Every notes folder, fact store and app-data folder lives under tmp_path. The OS
app-data folder is redirected to tmp_path for every test so nothing can reach
the real one.
"""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "writers"))

from corrections_helpers import CVault  # noqa: E402


@pytest.fixture(autouse=True)
def _guard_app_data(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-guard"))
    monkeypatch.setenv("HOME", str(tmp_path / "home-guard"))


@pytest.fixture
def cv(tmp_path) -> CVault:
    return CVault(tmp_path)
