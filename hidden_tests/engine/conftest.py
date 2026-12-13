import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from archivist.engine import Engine

from .helpers import Rig


@pytest.fixture
def workspace(monkeypatch):
    scratch = Path(__file__).resolve().parents[2] / "tests" / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="engine-hidden-") as name:
        path = Path(name)
        for var in ("HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "TMPDIR"):
            monkeypatch.setenv(var, str(path))
        yield path


@pytest.fixture
def rig(workspace):
    return Rig(workspace)


@pytest.fixture
def engine(rig):
    with_engine = Engine(rig.components, data_dir=rig.data,
                         now=lambda: datetime(2025, 1, 2, tzinfo=timezone.utc))
    try:
        yield with_engine
    finally:
        with_engine.close()
