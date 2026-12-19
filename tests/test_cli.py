"""CLI tests (typer.testing.CliRunner) with a fake-backed engine."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import typer
from typer.testing import CliRunner

from _engine_fakes import STORES, FakeAnswer, FakeModels, FakeVision, components, make_vault
from archivist import catalog, cli
from archivist.engine import NOT_FOUND_TEXT, Engine
from archivist.runtime import DownloadPlan, ModelSetupError, ModelStore, VerifiedArtifact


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


@pytest.fixture
def setup_plan(tmp_path, monkeypatch):
    from archivist import model_assembly

    data = tmp_path / "data"
    artifact = catalog.Artifact(
        path="profiles/fake.gguf", size_bytes=17, sha256="sha256:" + "a" * 64,
        url="https://huggingface.co/test/fixture/resolve/" + "1" * 40 + "/fake.gguf",
    )
    plan = DownloadPlan(
        store=ModelStore(root=data / "models", mode="app_data"),
        files=(artifact,), total_bytes=17, purpose="Install fixture models",
    )
    calls = []

    def plan_setup(data_dir):
        assert data_dir == data
        return plan

    def complete_setup(data_dir, displayed, consent=None):
        calls.append((data_dir, displayed, consent))
        typer.echo("Fake setup completion")
        return (VerifiedArtifact(artifact=artifact, local_path=displayed.store.root / artifact.path),)

    def no_vault():
        pytest.fail("setup should not create a vault engine")

    monkeypatch.setattr(cli, "app_data_dir", lambda: data)
    monkeypatch.setattr(cli, "make_engine", no_vault)
    monkeypatch.setattr(model_assembly, "plan_setup", plan_setup)
    monkeypatch.setattr(model_assembly, "complete_setup", complete_setup)
    monkeypatch.setattr(typer, "get_text_stream", lambda name: SimpleNamespace(isatty=lambda: False))
    return model_assembly, data, plan, calls


def test_setup_noninteractive_displays_plan_but_requires_yes(setup_plan):
    _, _, plan, calls = setup_plan
    result = run("setup")
    assert result.exit_code == 1, result.output
    assert plan.files[0].path in result.stdout and "Total download: 17 bytes" in result.stdout
    assert 'Run "archivist setup --yes"' in result.stderr
    assert calls == []


def test_setup_yes_approves_only_the_exact_displayed_plan(setup_plan):
    _, data, plan, calls = setup_plan
    result = run("setup", "--yes")
    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    target, displayed, consent = calls[0]
    assert target == data and displayed is plan and consent.plan == plan and consent.approved
    before, _, after = result.stdout.partition("Fake setup completion")
    artifact = plan.files[0]
    for field in (str(plan.store.root), artifact.path, artifact.url, artifact.sha256, "17 bytes"):
        assert field in before, result.output
    assert "Verified 1 model file(s)." in after


@pytest.mark.parametrize(("input", "expected"), [("y\n", 0), ("n\n", 1), ("", 1)])
def test_setup_interactive_requires_confirmation(setup_plan, monkeypatch, input, expected):
    _, _, plan, calls = setup_plan
    monkeypatch.setattr(typer, "get_text_stream", lambda name: SimpleNamespace(isatty=lambda: True))
    result = run("setup", input=input)
    assert result.exit_code == expected, result.output
    assert result.output.index("Total download: 17 bytes") < result.output.index("Download exactly")
    if expected:
        assert not calls and "no files downloaded" in result.stderr
    else:
        assert len(calls) == 1 and calls[0][2].plan == plan


def test_setup_verifies_predownloaded_override_without_consent(setup_plan, monkeypatch):
    assembly, data, plan, calls = setup_plan
    offline = DownloadPlan(
        store=ModelStore(root=data / "offline", mode="predownloaded"), files=(),
        total_bytes=0, purpose=plan.purpose,
    )
    monkeypatch.setattr(assembly, "plan_setup", lambda data_dir: offline)
    result = run("setup")
    assert result.exit_code == 0, result.output
    assert "read-only ARCHIVIST_MODELS_DIR" in result.stdout and "Total download: 0 bytes" in result.stdout
    assert calls == [(data, offline, None)]


def test_setup_reports_broken_override_without_downloading(setup_plan, monkeypatch):
    assembly, _, _, calls = setup_plan

    def broken(data_dir):
        raise ModelSetupError("fake.gguf SHA-256 mismatch in read-only override")

    monkeypatch.setattr(assembly, "plan_setup", broken)
    result = run("setup", "--yes")
    assert result.exit_code == 1 and "read-only override" in result.stderr
    assert not calls and result.stdout == ""


def test_normal_commands_use_the_lazy_release_delegate_but_never_setup(tmp_path, monkeypatch):
    from archivist import model_assembly

    root = tmp_path / "vault"
    data = tmp_path / "data"
    root.mkdir()
    (root / "note.md").write_text("The golden lantern stands by the window.")
    assembled = []

    def assemble(data_dir):
        assembled.append(data_dir)
        return components()

    def no_setup(*args, **kwargs):
        pytest.fail("normal commands must not plan or perform downloads")

    monkeypatch.setattr(cli, "app_data_dir", lambda: data)
    monkeypatch.setattr(model_assembly, "default_components", assemble)
    monkeypatch.setattr(model_assembly, "plan_setup", no_setup)
    monkeypatch.setattr(model_assembly, "complete_setup", no_setup)
    assert run("--help").exit_code == 0
    assert run("status", root).exit_code == 3
    assert run("ask", root, "Where is the lantern?").exit_code == 0
    assert not assembled
    assert run("sync", root).exit_code == 0
    assert assembled == [data]
    assert run("ask", root, "Where is the lantern?").exit_code == 0
    assert assembled == [data, data]
