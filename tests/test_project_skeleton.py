import re
from importlib.metadata import version

from typer.testing import CliRunner

import archivist
from archivist import _core
from archivist.cli import app


def test_package_version_matches_installed_metadata():
    expected = version("archivist-rag")
    assert archivist.__version__ == expected, (archivist.__version__, expected)
    assert re.fullmatch(r"\d+\.\d+\.\d+.*", archivist.__version__)


def test_core_extension_version_matches_package():
    assert _core.__version__ == archivist.__version__, (
        _core.__version__,
        archivist.__version__,
    )


def test_cli_exposes_help():
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    assert "Local notes assistant" in result.output
