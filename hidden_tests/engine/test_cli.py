import json
import re

import pytest
from typer.testing import CliRunner

from archivist import cli
from archivist.engine import Engine
from archivist.runtime import ModelRuntimeError
from archivist.types import Location

from .helpers import completion, eq, hit, includes


@pytest.fixture
def cli_runner(monkeypatch, rig):
    monkeypatch.setattr(cli, "app_data_dir", lambda: rig.data)
    monkeypatch.setattr(cli, "make_engine", lambda *args, **kwargs: Engine(rig.components, data_dir=rig.data))
    runner = CliRunner()

    def invoke(*args, stdin=None):
        return runner.invoke(cli.app, list(args), input=stdin, color=False, terminal_width=100)

    return invoke


def exit_is(args, result, expected):
    observed = f"exit={result.exit_code}; stdout={result.stdout!r}; stderr={result.stderr!r}; exception={result.exception!r}"
    assert result.exit_code == expected, f"input={args!r}; expected exit={expected}; actual {observed}"


def stale_notice(output):
    return re.search(r"stale|out of date|out.of.date", output, flags=re.IGNORECASE) is not None


def test_cli_status_stale_current_and_saved_root(cli_runner, rig):
    rig.note("_entry.md", "The archive opened.")
    status = ("status", str(rig.root))
    result = cli_runner(*status)
    exit_is(status, result, 3)
    includes("human underscore warning names the user source", result.stdout + result.stderr, "_entry.md")
    eq("first status with sources performs no model load", rig.builds, 0)
    sync = ("sync", str(rig.root))
    exit_is(sync, cli_runner(*sync), 0)
    eq("last scope kept outside vault", (rig.data / "last_root.json").is_file(), True)
    exit_is(("status",), cli_runner("status"), 0)


def test_cli_usage_help_and_version(cli_runner, rig):
    result = cli_runner("ask", "Where is the bell?")
    exit_is(("ask", "Where is the bell?", "no saved root"), result, 2)
    eq("usage fault goes to stderr", bool(result.stderr.strip()), True)
    help_result = cli_runner("--help")
    exit_is(("--help",), help_result, 0)
    for command in ("ask", "chat", "probe", "status", "sync"):
        includes("top-level help lists commands", help_result.stdout, command)
    version = cli_runner("--version")
    exit_is(("--version",), version, 0)
    eq("version line includes program name and a version", bool(re.fullmatch(r"archivist\s+\S+", version.stdout.strip())),
       True)
    eq("usage, help, and version assemble no models", rig.builds, 0)


def test_cli_stale_json_asks_last_published_index_and_last_root(cli_runner, rig):
    quote = "The silver bell rang."
    rig.note("route.md", f"## Arrival\n\n{quote}\n")
    sync = ("sync", str(rig.root))
    exit_is(sync, cli_runner(*sync), 0)
    rig.note("route.md", "A new edit has not been indexed.")
    rig.index.hits = (hit(1, quote),)
    rig.models.responses = [completion((quote, quote, 0))]
    args = ("ask", "When did the bell ring?", "--json")
    result = cli_runner(*args)
    exit_is(args, result, 0)
    eq("stale warning on stderr, not inside data output", stale_notice(result.stderr), True)
    try:
        actual = json.loads(result.stdout)
    except ValueError:
        actual = result.stdout  # report contaminated stdout in the failed assertion
    eq(args, actual, {
        "status": "verified", "summary": quote, "closest_note": None,
        "claims": [{"text": quote, "quote": quote, "source": {
            "file": "route.md", "location": {"heading": "Arrival", "page": None, "timestamp": None},
        }}],
    })
    eq("single positional is the question, not a vault path", rig.index.searches, [args[1]])
    eq("query does not sync stale sources", len(rig.index.updates), 1)


def test_cli_text_renders_partial_citations_then_not_found_with_nearest_note(cli_runner, rig):
    quote = "The silver bell rang."
    rig.note("route.md", f"## Arrival\n\n{quote}\n")
    sync = ("sync", str(rig.root))
    exit_is(sync, cli_runner(*sync), 0)
    rig.index.hits = (hit(1, quote),)
    missing = ("An ungrounded detail.", "An ungrounded detail.", 0)
    rig.models.responses = [completion(missing), completion((quote, quote, 0), missing)]
    args = ("ask", str(rig.root), "What happened?")
    result = cli_runner(*args)
    exit_is(args, result, 0)
    for required in (quote.lower(), "partial", "route.md", "arrival"):
        includes(args, result.stdout.lower(), required)
    eq("unsupported claim is not printed", missing[0] in result.stdout, False)

    rig.models.responses = [completion(missing), completion(missing)]
    args = ("ask", "Tell me the unrelated detail.")
    absence = cli_runner(*args)
    exit_is(args, absence, 0)
    includes(args, absence.stdout, "Not found in your notes.")
    includes(args, absence.stdout, "Closest note: route.md")


@pytest.mark.parametrize(("file", "location", "anchor_pattern"), [
    ("scan.pdf.md", Location(page=7), r"(?:page|p\.)\s*7\b"),
    ("tape.wav.md", Location(timestamp="00:02:19"), r"\b00:02:19\b"),
])
def test_cli_text_citations_keep_page_or_timestamp(cli_runner, rig, file, location, anchor_pattern):
    sentence = "The clock stopped."
    rig.note(file, sentence)
    sync = ("sync", str(rig.root))
    exit_is(sync, cli_runner(*sync), 0)
    rig.index.hits = (hit(1, sentence, file=file, location=location),)
    rig.models.responses = [completion((sentence, sentence, 0))]
    args = ("ask", "What stopped?")
    result = cli_runner(*args)
    exit_is(args, result, 0)
    includes((file, location), result.stdout, file)
    assert re.search(anchor_pattern, result.stdout, re.IGNORECASE), (
        f"input={(file, location)!r}; expected anchor matching {anchor_pattern!r}; actual={result.stdout!r}"
    )


def test_cli_reports_sync_and_model_faults_on_stderr_and_closes(cli_runner, rig):
    sentence = "An entry for the archive."
    rig.note("route.md", sentence)
    rig.index.update_error = OSError("fake index publication failure")
    sync = ("sync", str(rig.root))
    result = cli_runner(*sync)
    exit_is(sync, result, 1)
    includes("sync issue appears on stderr", result.stderr, "fake index publication failure")
    eq("sync error closes injected models", rig.models.close_count, 1)

    rig.index.update_error = None
    exit_is(sync, cli_runner(*sync), 0)
    rig.index.hits = (hit(1, sentence),)
    rig.models.responses = [ModelRuntimeError("fake answer runtime unavailable")]
    args = ("ask", "What did we file?", "--json")
    result = cli_runner(*args)
    exit_is(args, result, 1)
    includes("runtime fault appears on stderr", result.stderr, "fake answer runtime unavailable")
    eq("failed JSON ask does not emit a fabricated answer", result.stdout, "")
    eq("models closed after both sync commands and failed ask", rig.models.close_count, 3)


@pytest.mark.parametrize("last_line", [":quit\n", ""])
def test_cli_chat_handles_quit_and_eof_and_reuses_index(cli_runner, rig, last_line):
    sentence = "The silver bell rang."
    rig.note("route.md", sentence)
    sync = ("sync", str(rig.root))
    exit_is(sync, cli_runner(*sync), 0)
    rig.index.hits = (hit(1, sentence),)
    rig.models.responses = [completion((sentence, sentence, 0)), completion((sentence, sentence, 0))]
    before = len(rig.index.opens)
    args = ("chat", str(rig.root))
    result = cli_runner(*args, stdin="What rang?\nRemind me.\n" + last_line)
    exit_is((args, last_line), result, 0)
    eq("chat control lines never search", rig.index.searches, ["What rang?", "Remind me."])
    eq("one index handle for both chat queries", len(rig.index.opens) - before, 1)
    eq("chat closes the model group at end of command", rig.models.close_count, 2)
