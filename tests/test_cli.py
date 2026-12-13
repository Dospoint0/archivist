"""CLI tests (typer.testing.CliRunner) with a fake-backed engine."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from _engine_fakes import STORES, FakeAnswer, FakeModels, FakeVision, components, make_vault
from archivist import catalog, cli
from archivist.engine import NOT_FOUND_TEXT, Engine


@pytest.fixture
def env(tmp_path, monkeypatch):
    STORES.clear()
    data = tmp_path / "data"
    state = {"models": FakeModels(), "engines": []}

    def make_engine():
        engine = Engine(components(state["models"]), data_dir=data)
        state["engines"].append(engine)
        return engine

    monkeypatch.setattr(cli, "app_data_dir", lambda: data)
    monkeypatch.setattr(cli, "make_engine", make_engine)
    state["root"] = make_vault(tmp_path / "vault")
    yield state
    STORES.clear()


def run(*args, input=None):
    return CliRunner().invoke(cli.app, [str(a) for a in args], input=input)


def test_help_and_version():
    result = run("--help")
    assert result.exit_code == 0 and "Local notes assistant" in result.output
    version = run("--version")
    assert version.exit_code == 0 and version.stdout.startswith("archivist ")


def test_status_stale_then_up_to_date(env):
    root = env["root"]
    result = run("status", root)
    assert result.exit_code == 3, result.output
    assert 'Index out of date: 5 new, 0 changed, 0 deleted. Run "archivist sync".' in result.stderr
    assert "Index: out of date" in result.stdout
    assert not (root / ".archivist").exists()
    sync = run("sync", root)
    assert sync.exit_code == 0, sync.stderr
    assert 'Index out of date: 5 new, 0 changed, 0 deleted. Run "archivist sync".' in sync.stderr
    assert sync.stdout.strip() == "Synced: 5 new, 0 changed, 0 deleted, 0 repaired."
    status = run("status")  # last used root
    assert status.exit_code == 0, status.output
    assert "Index: up to date" in status.stdout and status.stderr == ""


def test_no_root_is_a_usage_error(env):
    assert run("status").exit_code == 2
    assert run("ask", "Who?").exit_code == 2
    assert run("status", env["root"] / "nope").exit_code == 2
    assert run("ask", "a", "b", "c").exit_code == 2


def test_sync_errors_exit_1(env):
    env["models"] = FakeModels(vision=FakeVision(fail_on=(1,)))
    result = run("sync", env["root"])
    assert result.exit_code == 1
    assert "campaign/map.png [convert]" in result.stderr
    assert result.stdout.startswith("Synced: 4 new")


def test_runtime_error_exit_1(env):
    env["models"] = FakeModels(broken={"embedding"})
    result = run("sync", env["root"])
    assert result.exit_code == 1
    assert "Error: embedding model failed to load" in result.stderr
    assert result.stdout == ""
    assert env["models"].closed


def test_underscore_warning_on_first_sync_and_status(env):
    root = env["root"]
    (root / "_mine.md").write_text("mine\n", encoding="utf-8")
    first = run("sync", root)
    assert "_mine.md" in first.stderr and 'start with "_"' in first.stderr
    second = run("sync", root)
    assert 'start with "_"' not in second.stderr
    assert 'start with "_"' in run("status", root).stderr


def test_include_hidden_flag_stored(env):
    root = env["root"]
    assert run("sync", root, "--include-hidden").exit_code == 0
    data = json.loads((root / ".archivist" / "settings.json").read_text())
    assert data == {"version": 1, "include_hidden": True}
    assert run("sync", root, "--exclude-hidden").exit_code == 0
    assert json.loads((root / ".archivist" / "settings.json").read_text())["include_hidden"] is False


def test_ask_text_json_and_last_root(env):
    root = env["root"]
    run("sync", root)
    result = run("ask", root, "Who gave the lantern quest?")
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert "lantern" in lines[0]
    assert any(line.strip().startswith('"') and "›" in line for line in lines), result.stdout
    as_json = run("ask", "--json", "Who gave the lantern quest?")  # last used root
    assert as_json.exit_code == 0, as_json.output
    answer = json.loads(as_json.stdout)
    assert answer["status"] == "verified" and answer["claims"]


def test_ask_stale_notice_and_not_found(env):
    root = env["root"]
    run("sync", root)
    (root / "new.md").write_text("A brand new note.\n", encoding="utf-8")
    env["models"] = FakeModels(answer=FakeAnswer(script=[lambda p: [], lambda p: []]))
    result = run("ask", root, "Who gave the lantern quest?")
    assert result.exit_code == 0
    assert "Index out of date: 1 new" in result.stderr
    assert result.stdout.splitlines()[0] == NOT_FOUND_TEXT
    assert "Closest note: campaign/session1.md" in result.stdout


def test_chat_quits_and_reuses_engine(env):
    root = env["root"]
    run("sync", root)
    env["engines"].clear()
    result = run("chat", root, input="Who gave the lantern quest?\n\nWhat about the dragon?\n:quit\nignored\n")
    assert result.exit_code == 0, result.output
    assert len(env["engines"]) == 1
    assert env["models"].borrows.count("ask") == 2
    assert "Smaug" in result.stdout
    eof = run("chat", root, input="")
    assert eof.exit_code == 0


def _hardware(status="visible"):
    gpus = ()
    if status == "visible":
        gpus = (catalog.NvidiaDevice(uuid="GPU-1", name="Fake GPU", total_vram_bytes=8_000_000_000,
                                     free_vram_bytes=7_000_000_000, compute_capability=(8, 9)),)
    return catalog.HardwareInfo(
        nvidia_status=status, nvidia_detail=None if status == "visible" else "no NVIDIA GPU",
        driver_version="1.0" if status == "visible" else None, gpus=gpus,
        total_ram_bytes=8_000_000_000, logical_cpus=8,
    )


def test_probe_reports_issues_and_selection(env, monkeypatch):
    monkeypatch.setattr(catalog, "probe_hardware", lambda: _hardware("no_device"))
    result = run("probe")
    assert result.exit_code == 1
    assert "no_device" in result.stdout and "No proven model plan" in result.stdout

    selection = catalog.Selection(
        gpu_uuid="GPU-1",
        ingest=(catalog.RoleChoice(role="audio", profile_id="whisper-x"),),
        ask=catalog.AnswerGroup(embedding_profile_id="e", reranker_profile_id="r",
                                answer_profile_id="a", support_check=False),
    )
    monkeypatch.setattr(catalog, "probe_hardware", lambda: _hardware())
    monkeypatch.setattr(catalog, "select_models",
                        lambda cat, hw: catalog.SelectionResult(selection=selection, issues=()))
    ok = run("probe", "--force")
    assert ok.exit_code == 0, ok.output
    assert "audio: whisper-x" in ok.stdout and "Fake GPU" in ok.stdout


def test_probe_error_exit_1(env, monkeypatch):
    def boom():
        raise catalog.ProbeError("RAM probe failed")

    monkeypatch.setattr(catalog, "probe_hardware", boom)
    result = run("probe")
    assert result.exit_code == 1 and "RAM probe failed" in result.stderr
