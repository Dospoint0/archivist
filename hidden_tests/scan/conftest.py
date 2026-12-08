"""Shared fixtures for black-box tests of archivist.scan (helpers: scan_helpers.py).

Every test builds its own notes folder under tmp_path. The real notes folder
and the real app-data folder are never touched: XDG_DATA_HOME (and HOME) are
redirected to tmp dirs for every test (autouse), and tests pass state_path
under tmp_path.
"""

from __future__ import annotations

import importlib
import os
import sys

import pytest

# Make scan_helpers importable regardless of pytest's import mode.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------- modules


class _LazyModule:
    """Imports the module on first attribute access, inside the test body, so a
    missing module shows up as a test failure (ImportError), not a setup error."""

    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        return getattr(importlib.import_module(self._name), attr)


@pytest.fixture
def S():
    """The module under test: archivist.scan."""
    return _LazyModule("archivist.scan")


@pytest.fixture
def E():
    return _LazyModule("archivist.errors")


# --------------------------------------------------------------------------- isolation


@pytest.fixture(autouse=True)
def _guard_app_data(tmp_path, monkeypatch):
    """Redirect the OS app-data folder so nothing can reach the real one."""
    guard = tmp_path / "xdg-guard"
    monkeypatch.setenv("XDG_DATA_HOME", str(guard))
    monkeypatch.setenv("HOME", str(tmp_path / "home-guard"))
    return guard


@pytest.fixture
def xdg_guard(_guard_app_data):
    return _guard_app_data


@pytest.fixture
def notes(tmp_path):
    root = tmp_path / "notes"
    root.mkdir()
    return root


@pytest.fixture
def state(tmp_path):
    """Explicit state file location under tmp_path, outside the notes folder."""
    return tmp_path / "app-data" / "state.json"
