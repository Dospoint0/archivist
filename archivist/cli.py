"""Command-line front end (D33, S-21..S-26): status, sync, ask, chat, probe, setup.

The engine runs in-process (S-22). Tests replace `make_engine` and `app_data_dir`.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Optional

import typer

from archivist.errors import ArchivistError

if TYPE_CHECKING:
    from archivist.engine import Engine
    from archivist.types import Answer, Citation

app = typer.Typer(help="Local notes assistant.")

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_STALE = 0, 1, 2, 3


# --- seams ----------------------------------------------------------------------------


def app_data_dir() -> Path:
    """App-data root (D22, D53)."""
    import platformdirs

    return Path(platformdirs.user_data_dir("archivist"))


def make_engine() -> Engine:
    from archivist.engine import Engine

    return Engine(data_dir=app_data_dir())


# --- helpers ---------------------------------------------------------------------------


def _err(message: str) -> None:
    typer.echo(message, err=True)


def _last_root_file() -> Path:
    return app_data_dir() / "last_root.json"


def _save_last_root(root: Path) -> None:
    path = _last_root_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f".last_root.{uuid.uuid4().hex}.tmp")
        temp.write_text(json.dumps({"root": str(root)}), encoding="utf-8")
        os.replace(temp, path)
    except OSError as exc:  # remembering the folder is a convenience only
        _err(f"Warning: could not remember the notes folder: {exc}")


def _load_last_root() -> Path | None:
    try:
        data = json.loads(_last_root_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    root = data.get("root") if isinstance(data, dict) else None
    return Path(root) if isinstance(root, str) and root else None


def _resolve_root(given: str | None) -> Path:
    if given is None:
        root = _load_last_root()
        if root is None:
            raise typer.BadParameter(
                "no notes folder given and none used before", param_hint="ROOT"
            )
    else:
        root = Path(given)
    root = root.expanduser().absolute()
    if not root.is_dir():
        raise typer.BadParameter(f"not a folder: {root}", param_hint="ROOT")
    return root


def _stale_line(scan: object) -> str:
    return (
        f"Index out of date: {len(scan.new)} new, {len(scan.changed)} changed, "  # type: ignore[attr-defined]
        f"{len(scan.deleted)} deleted. Run \"archivist sync\"."  # type: ignore[attr-defined]
    )


def _underscore_warning(names: tuple[str, ...]) -> str:
    example = names[0]
    more = f" and {len(names) - 1} more" if len(names) > 1 else ""
    return (
        f"Warning: {example}{more} start with \"_\"; Archivist uses \"_\" names for its own "
        "files, so please don't start your own file names with an underscore."
    )


def _cite(citation: Citation) -> str:
    location = citation.location
    if location.heading is not None:
        return f"{citation.file} › {location.heading}"
    if location.page is not None:
        return f"{citation.file}, p. {location.page}"
    if location.timestamp is not None:
        return f"{citation.file} @ {location.timestamp}"
    return citation.file


def _render(answer: Answer) -> str:
    from archivist.engine import NOT_FOUND_TEXT

    if answer.status == "not_found" or not answer.claims:
        lines = [NOT_FOUND_TEXT]
        if answer.closest_note:
            lines.append(f"Closest note: {answer.closest_note}")
        return "\n".join(lines)
    if all(c.text == c.quote for c in answer.claims):
        lines = [f'"{c.text}" — {_cite(c.source)}' for c in answer.claims]
    else:
        lines = [answer.claims[0].text, ""]
        for claim in answer.claims:
            lines.append(f"- {claim.text}")
            lines.append(f"  \"{claim.quote}\" — {_cite(claim.source)}")
    if answer.status == "partial":
        lines.append("")
        lines.append("Partial answer: statements that could not be verified were left out.")
    return "\n".join(lines)


def _fail(exc: BaseException) -> typer.Exit:
    _err(f"Error: {exc}")
    return typer.Exit(EXIT_ERROR)


def _version(value: bool) -> None:
    if value:
        from archivist import __version__

        typer.echo(f"archivist {__version__}")
        raise typer.Exit()


# --- commands ---------------------------------------------------------------------------


@app.callback()
def main(
    version: Annotated[
        Optional[bool],
        typer.Option("--version", callback=_version, is_eager=True, help="Show the version and exit."),
    ] = None,
) -> None:
    """Run Archivist commands."""


@app.command()
def status(root: Annotated[Optional[str], typer.Argument(help="Notes folder (default: last used).")] = None) -> None:
    """Show whether the index is out of date (exit 3 when it is)."""
    path = _resolve_root(root)
    try:
        with make_engine() as engine:
            result = engine.status(path)
    except (ArchivistError, OSError, RuntimeError) as exc:
        raise _fail(exc) from exc
    _save_last_root(path)
    scan = result.scan
    typer.echo(f"Notes folder: {path}")
    if scan.stale:
        typer.echo(
            f"Index: out of date ({len(scan.new)} new, {len(scan.changed)} changed, "
            f"{len(scan.deleted)} deleted)"
        )
    else:
        typer.echo("Index: up to date")
    if scan.edited or scan.missing or scan.orphaned:
        typer.echo(
            f"Generated files: {len(scan.edited)} corrected by you, {len(scan.missing)} missing, "
            f"{len(scan.orphaned)} orphaned"
        )
    for error in scan.errors:
        typer.echo(f"Unreadable: {error.path}: {error.message}")
    if result.pending_aliases:
        typer.echo("Aliases found since you edited _aliases.md (add them if they are right):")
        for line in result.pending_aliases:
            typer.echo(f"- {line}")
    if result.underscore_names:
        _err(_underscore_warning(result.underscore_names))
    if scan.stale:
        _err(_stale_line(scan))
        raise typer.Exit(EXIT_STALE)


@app.command()
def sync(
    root: Annotated[Optional[str], typer.Argument(help="Notes folder (default: last used).")] = None,
    include_hidden: Annotated[
        Optional[bool],
        typer.Option(
            "--include-hidden/--exclude-hidden",
            help="Include hidden files and folders; stored in <notes>/.archivist/settings.json.",
        ),
    ] = None,
) -> None:
    """Convert, link and index new or changed notes."""
    path = _resolve_root(root)
    try:
        with make_engine() as engine:
            first = not engine.has_synced(path)
            before = engine.status(path)
            if before.scan.stale:
                _err(_stale_line(before.scan))
            if first and before.underscore_names:
                _err(_underscore_warning(before.underscore_names))
            _err(f"Syncing {path} …")
            report = engine.sync(path, include_hidden=include_hidden)
    except (ArchivistError, OSError, RuntimeError) as exc:
        raise _fail(exc) from exc
    _save_last_root(path)
    typer.echo(
        f"Synced: {len(report.created)} new, {len(report.updated)} changed, "
        f"{len(report.deleted)} deleted, {len(report.repaired)} repaired."
    )
    for issue in report.errors:
        _err(f"Error: {issue.path or '(index)'} [{issue.step}]: {issue.message}")
    if report.errors:
        _err(f"{len(report.errors)} item(s) failed and will be retried by the next sync.")
        raise typer.Exit(EXIT_ERROR)


@app.command()
def ask(
    args: Annotated[list[str], typer.Argument(metavar="[ROOT] QUESTION", help="Optional notes folder, then the question (quote it).")],
    as_json: Annotated[bool, typer.Option("--json", help="Print the Answer object as JSON.")] = False,
) -> None:
    """Answer a question from your notes, with verified sources."""
    if len(args) == 1:
        root, question = None, args[0]
    elif len(args) == 2:
        root, question = args
    else:
        raise typer.BadParameter("expected [ROOT] QUESTION; quote a question with spaces")
    if not question.strip():
        raise typer.BadParameter("the question is empty", param_hint="QUESTION")
    path = _resolve_root(root)
    try:
        with make_engine() as engine:
            state = engine.status(path)
            if state.scan.stale:
                _err(_stale_line(state.scan))
            answer = engine.ask(path, question)
    except (ArchivistError, OSError, RuntimeError) as exc:
        raise _fail(exc) from exc
    _save_last_root(path)
    typer.echo(answer.model_dump_json() if as_json else _render(answer))


@app.command()
def chat(root: Annotated[Optional[str], typer.Argument(help="Notes folder (default: last used).")] = None) -> None:
    """Ask follow-up questions with the models kept loaded; :quit or EOF exits."""
    path = _resolve_root(root)
    stdin = typer.get_text_stream("stdin")
    try:
        with make_engine() as engine:
            state = engine.status(path)
            if state.scan.stale:
                _err(_stale_line(state.scan))
            _save_last_root(path)
            while True:
                _err("> ")
                line = stdin.readline()
                if not line:
                    break
                question = line.strip()
                if question == ":quit":
                    break
                if not question:
                    continue
                typer.echo(_render(engine.ask(path, question)))
                typer.echo("")
    except (ArchivistError, OSError, RuntimeError) as exc:
        raise _fail(exc) from exc


@app.command()
def probe(
    force: Annotated[bool, typer.Option("--force", help="Probe again now (no cached probe is kept yet).")] = False,
) -> None:
    """Check the GPU and report the selected model plan for this machine."""
    from archivist import catalog

    del force  # every probe is fresh; there is no stored result to bypass yet
    try:
        hardware = catalog.probe_hardware()
        metadata = catalog.load_catalog()
        result = catalog.select_models(metadata, hardware)
    except (ArchivistError, OSError, RuntimeError) as exc:
        raise _fail(exc) from exc
    typer.echo(f"NVIDIA: {hardware.nvidia_status}" + (f" ({hardware.nvidia_detail})" if hardware.nvidia_detail else ""))
    if hardware.driver_version:
        typer.echo(f"Driver: {hardware.driver_version}")
    for gpu in hardware.gpus:
        typer.echo(
            f"GPU: {gpu.name} — {gpu.free_vram_bytes / 1e9:.1f} GB free of {gpu.total_vram_bytes / 1e9:.1f} GB"
        )
    typer.echo(f"RAM: {hardware.total_ram_bytes / 1e9:.1f} GB")
    if result.selection is not None:
        selection = result.selection
        pinned = catalog.is_preset(metadata)
        label = "Fixed model plan" if pinned else "Proven model plan"
        typer.echo(f"{label} on GPU {selection.gpu_uuid}:")
        for choice in selection.ingest:
            typer.echo(f"- {choice.role}: {choice.profile_id}")
        group = selection.ask
        if pinned:
            typer.echo(f"- CPU: {group.embedding_profile_id}, {group.reranker_profile_id}, TinyRoBERTa, DeBERTa")
            typer.echo(f"- GPU: Intern-Decision-4B, {group.answer_profile_id} on disagreement (intern_all_check)")
            return
        typer.echo(
            f"- ask: embedding {group.embedding_profile_id}, reranker {group.reranker_profile_id}, "
            f"answer {group.answer_profile_id}, support check {'on' if group.support_check else 'off'}"
        )
        return
    typer.echo("No proven model plan for this machine:")
    for issue in result.issues:
        role = f" ({issue.role})" if issue.role else ""
        typer.echo(f"- {issue.code}{role}: {issue.detail}")
    raise typer.Exit(EXIT_ERROR)


@app.command()
def setup(
    yes: Annotated[bool, typer.Option("--yes", help="Approve the displayed download plan.")] = False,
) -> None:
    """Verify local models or explicitly install missing selected model files."""
    from archivist.model_assembly import complete_setup, plan_setup
    from archivist.runtime import DownloadConsent

    data_dir = app_data_dir()
    try:
        plan = plan_setup(data_dir)
    except (ArchivistError, OSError, RuntimeError) as exc:
        raise _fail(exc) from exc

    typer.echo(f"Model setup: {plan.purpose}")
    typer.echo(f"Model folder: {plan.store.root}")
    if plan.store.mode == "predownloaded":
        typer.echo("Using the read-only ARCHIVIST_MODELS_DIR override.")
    for artifact in plan.files:
        typer.echo(f"- {artifact.path} ({artifact.size_bytes} bytes)")
        typer.echo(f"  {artifact.url}")
        typer.echo(f"  {artifact.sha256}")
    typer.echo(f"Total download: {plan.total_bytes} bytes")

    consent = None
    if plan.files:
        if not yes:
            if not typer.get_text_stream("stdin").isatty():
                _err('No files downloaded. Run "archivist setup --yes" to approve the displayed plan.')
                raise typer.Exit(EXIT_ERROR)
            try:
                approved = typer.confirm("Download exactly these files?", default=False, err=True)
            except typer.Abort:
                approved = False
            if not approved:
                _err("Setup cancelled; no files downloaded.")
                raise typer.Exit(EXIT_ERROR)
        consent = DownloadConsent(plan=plan, approved=True)
        _err("Downloading and verifying model files …")
    else:
        _err("Verifying local model files …")

    try:
        verified = complete_setup(data_dir, plan, consent)
    except (ArchivistError, OSError, RuntimeError) as exc:
        raise _fail(exc) from exc
    typer.echo(f"Verified {len(verified)} model file(s).")


if __name__ == "__main__":
    app()
