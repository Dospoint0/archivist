import hashlib
import json
import os

import pytest

from .helpers import eq, includes, tree


def error_named(case, action, name):
    actual = ()
    try:
        action()
    except Exception as exc:
        actual = tuple(cls.__name__ for cls in type(exc).__mro__)
    includes(case, actual, name)


def test_status_is_read_only_and_ignores_hidden_and_symlinked_sources(engine, rig):
    rig.note("_ledger.MD", "An unsigned receipt.")
    rig.note(".hidden/secret.md", "Invisible.")
    rig.note(".draft.txt", "Also invisible.")
    rig.note("image.heic", "Unsupported.")
    outside = rig.workspace / "other"
    outside.mkdir()
    (outside / "import.md").write_text("Not part of this vault.", encoding="utf-8")
    (rig.root / "linked.md").symlink_to(outside / "import.md")
    (rig.root / "linked-dir").symlink_to(outside, target_is_directory=True)
    before = tree(rig.workspace)

    status = engine.status(rig.root)
    eq("first scan of mixed visible/hidden/linked sources", status.scan.new, ("_ledger.MD",))
    eq("first scan without source state", status.scan.stale, True)
    eq("underscore warning lists only user source files", status.underscore_names, ("_ledger.MD",))
    eq("no prior alias edits", status.pending_aliases, ())
    eq("status does not assemble components", rig.builds, 0)
    eq("status must not write any scoped files", tree(rig.workspace), before)
    digest = hashlib.sha256(str(rig.root.resolve()).encode()).hexdigest()
    eq("vault-scoped state path", engine.state_path(rig.root), rig.data / "vaults" / digest / "state.json")


def test_persisted_hidden_setting_and_touch_without_content_change(engine, rig):
    visible = rig.note("visible.md", "Visible entry.")
    rig.note(".secret/extra.md", "Hidden entry.")
    rig.note(".archivist/never.md", "Application internals are not notes.")
    report = engine.sync(rig.root, include_hidden=True)
    eq("explicit --include-hidden sync", set(report.created), {"visible.md", ".secret/extra.md"})
    eq("include hidden sync issues", report.errors, ())
    setting = rig.root / ".archivist" / "settings.json"
    eq("persisted explicit hidden setting", json.loads(setting.read_bytes()),
       {"version": 1, "include_hidden": True})
    stat = visible.stat()
    os.utime(visible, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))
    status = engine.status(rig.root)
    eq("mtime-only source update", (status.scan.changed, status.scan.stale), ((), False))
    rig.note(".secret/extra.md", "The hidden entry changed.")
    eq("status uses persisted hidden opt-in", engine.status(rig.root).scan.changed, (".secret/extra.md",))

    engine.sync(rig.root, include_hidden=False)
    eq("persisted explicit hidden opt-out", json.loads(setting.read_bytes()),
       {"version": 1, "include_hidden": False})
    rig.note(".secret/extra.md", "Ignored after hidden opt-out.")
    eq("status uses new hidden opt-out", engine.status(rig.root).scan.changed, ())


@pytest.mark.parametrize("target", ["linked-settings", "linked-app-directory", "directory-settings"])
def test_explicit_setting_refuses_unsafe_targets(engine, rig, target):
    rig.note("note.md", "Keep this source intact.")
    external = rig.workspace / "outside"
    external.mkdir()
    (external / "settings.json").write_bytes(b'{"version":1,"include_hidden":false}')
    internal = rig.root / ".archivist"
    if target == "linked-app-directory":
        internal.symlink_to(external, target_is_directory=True)
    else:
        internal.mkdir()
        settings = internal / "settings.json"
        if target == "linked-settings":
            settings.symlink_to(external / "settings.json")
        else:
            settings.mkdir()
    before = (tree(rig.root), tree(external))

    error_named(target, lambda: engine.sync(rig.root, include_hidden=True), "ArchivistError")
    eq(f"{target} does not change the vault or external target", (tree(rig.root), tree(external)), before)
    eq(f"{target} does not commit state", engine.has_synced(rig.root), False)
    eq(f"{target} rejected before model assembly", rig.builds, 0)


def test_status_does_not_consume_a_symlinked_manifest(engine, rig):
    rig.note("letter.md", "Filed on the upper shelf.")
    eq("initial letter sync", engine.sync(rig.root).errors, ())
    manifest = rig.root / ".archivist" / "manifest.json"
    external = rig.workspace / "foreign-manifest.json"
    external.write_bytes(manifest.read_bytes())
    manifest.unlink()
    manifest.symlink_to(external)
    (rig.root / "letter.md.md").unlink()  # missing only if the foreign manifest is used
    before = tree(rig.workspace)

    try:
        status = engine.status(rig.root)
    except Exception as exc:
        includes("rejecting an unsafe manifest", tuple(cls.__name__ for cls in type(exc).__mro__),
                 "ArchivistError")
    else:
        eq("status must not classify paths from a foreign manifest", status.scan.missing, ())
    eq("status does not write or replace a manifest symlink", tree(rig.workspace), before)


@pytest.mark.parametrize("broken", ["state", "manifest"])
def test_corrupt_published_metadata_is_not_overwritten(engine, rig, broken):
    rig.note("letter.md", "Filed on the upper shelf.")
    eq("initial letter sync", engine.sync(rig.root).errors, ())
    metadata = {
        "state": (engine.state_path(rig.root), "StateError"),
        "manifest": (rig.root / ".archivist" / "manifest.json", "ManifestError"),
    }
    path, error = metadata[broken]
    path.write_bytes(b"{not valid JSON")
    before = tree(rig.workspace)

    error_named(f"status on corrupt {broken}", lambda: engine.status(rig.root), error)
    error_named(f"sync on corrupt {broken}", lambda: engine.sync(rig.root), error)
    eq(f"corrupt {broken} remains untouched and sources are preserved", tree(rig.workspace), before)


def test_cleanup_and_missing_file_repair_respect_manifest_ownership(engine, rig):
    source = rig.note("letter.md", "This letter is signed.")
    collisions = {
        "letter.md.md": b"My own note at the preferred companion name.\n",
        "_letter.md.md": b"My own note at the first fallback.\n",
        "lookalike.md": b"---\narchivist: true\n---\nMy file has a marker but is not manifest-owned.\n",
    }
    for name, text in collisions.items():
        (rig.root / name).write_bytes(text)
    eq("sync with a double companion collision", engine.sync(rig.root).errors, ())
    generated = rig.root / "__letter.md.md"
    eq("D60 second fallback exists", generated.is_file(), True)
    eq("original source bytes after companion creation", source.read_bytes(), b"This letter is signed.")
    eq("initial sync without explicit setting does not persist a setting",
       (rig.root / ".archivist" / "settings.json").exists(), False)
    generated.unlink()
    status = engine.status(rig.root)
    eq("missing generated companion makes index stale", (status.scan.missing, status.scan.stale),
       ((generated.name,), True))
    eq("sync repairs a missing generated path", engine.sync(rig.root).repaired, (generated.name,))
    eq("repaired file exists at manifest-owned fallback", generated.is_file(), True)
    source.unlink()
    eq("delete original and clean up only its owned output", engine.sync(rig.root).deleted, (source.name,))
    eq("manifest-owned orphan is removed", generated.exists(), False)
    eq("companion collisions and unowned marker preserved", {k: (rig.root / k).read_bytes() for k in collisions},
       collisions)
