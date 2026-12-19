import wave

from PIL import Image

from .helpers import eq, includes


def wav_file(path, frames):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        out.writeframes(b"\x01\x00" * frames)
    return path


def test_sync_runs_single_model_batches_in_order_then_noops(engine, rig):
    recording = wav_file(rig.root / "bell.wav", 256)
    picture = rig.root / "lantern.png"
    Image.new("RGB", (2, 2), color="white").save(picture)
    note = rig.note("route.md", "# Arrival\n\nWe reached the archive.")
    initial_bytes = {p.name: p.read_bytes() for p in (recording, picture, note)}

    report = engine.sync(rig.root)
    eq("first mixed media sync", set(report.created), set(initial_bytes))
    eq("first mixed media sync errors", report.errors, ())
    roles = ("speech", "vision", "extraction", "summarizer", "embedding")
    eq("serialized ingest model batches", rig.models.events,
       [(event, name) for name in roles for event in ("enter", "leave")])
    eq("original inputs preserved", {p: (rig.root / p).read_bytes() for p in initial_bytes}, initial_bytes)
    eq("index offset out of vault", rig.index.opens, [engine.vault_dir(rig.root) / "index"])
    includes("audio model output indexed as companion", rig.index.documents["bell.wav.md"].text,
             "[00:00:00] The archive bell rang.")
    includes("vision model output indexed as companion", rig.index.documents["lantern.png.md"].text,
             "The archive lantern glowed.")
    eq("clean status after sync", engine.status(rig.root).scan.stale, False)

    rig.models.events.clear()
    rig.index.updates.clear()
    clean = engine.sync(rig.root)
    eq("unchanged sync commits no source changes", (clean.created, clean.updated, clean.deleted, clean.errors),
       ((), (), (), ()))
    eq("unchanged sync borrows no model and does not publish anything", (rig.models.events, rig.index.updates),
       ([], []))


def test_incremental_sync_reextracts_changed_notes_and_removes_deleted_documents(engine, rig):
    rig.note("west/route.md", "We reached the archive.")
    removed = rig.note("west/spare.md", "We kept the spare map.")
    rig.note("east/stable.md", "The east wing did not change.")
    eq("seed three source notes", engine.sync(rig.root).errors, ())
    stable_doc = rig.index.documents["east/stable.md"]
    rig.index.updates.clear()
    rig.models.extractor.calls.clear()

    rig.note("west/route.md", "We finally reached the secure archive.")
    rig.note("west/new.md", "A second map has arrived.")
    removed.unlink()
    status = engine.status(rig.root).scan
    eq("before incremental sync", (status.new, status.changed, status.deleted, status.stale),
       (("west/new.md",), ("west/route.md",), ("west/spare.md",), True))
    report = engine.sync(rig.root)
    eq("incremental committed sources", (report.created, report.updated, report.deleted, report.errors),
       (("west/new.md",), ("west/route.md",), ("west/spare.md",), ()))
    calls = rig.models.extractor.calls
    eq("one extraction per new or changed short note", len(calls), 2)
    for text in ("secure archive", "A second map"):
        includes(f"extract {text!r}", "\n".join(calls), text)
    rewritten = {doc.file for batch, _ in rig.index.updates for doc in batch}
    eq("unmodified east-note document not republished", "east/stable.md" in rewritten, False)
    eq("unchanged document preserved", rig.index.documents["east/stable.md"], stable_doc)
    eq("deleted note removed from index", "west/spare.md" in rig.index.documents, False)
    eq("deleted source's companion removed", (rig.root / "west" / "spare.md.md").exists(), False)
    eq("incremental sync clears stale", engine.status(rig.root).scan.stale, False)


def test_index_failure_preserves_processed_state_and_retries_changes_and_deletions(engine, rig):
    changed = rig.note("route.md", "The old route went east.")
    removed = rig.note("spare.md", "This used to be a spare note.")
    eq("seed successfully published index", engine.sync(rig.root).errors, ())
    state = engine.state_path(rig.root)
    previous = state.read_bytes()
    published = dict(rig.index.documents)
    changed.write_text("The new route goes northeast.", encoding="utf-8")
    removed.unlink()
    rig.index.update_error = OSError("fake index publication failure")

    failed = engine.sync(rig.root)
    eq("index failure must not report source success", (failed.updated, failed.deleted), ((), ()))
    includes("record failing publication stage", {issue.step for issue in failed.errors}, "index")
    eq("index failure preserves committed state bytes", state.read_bytes(), previous)
    eq("index failure preserves published documents", rig.index.documents, published)
    pending = engine.status(rig.root).scan
    eq("changed and deleted paths still pending", (pending.changed, pending.deleted), ((changed.name,), (removed.name,)))

    rig.index.update_error = None
    retry = engine.sync(rig.root)
    eq("retry publishes both operations", (retry.updated, retry.deleted, retry.errors),
       ((changed.name,), (removed.name,), ()))
    eq("successful retry clears stale", engine.status(rig.root).scan.stale, False)


def test_failed_conversion_retains_last_companion_index_and_entity_facts(engine, rig):
    old = "Neri rang the archive bell."
    new = "Neri rang the bell twice."
    rig.models.transcripts = (old, new)
    rig.models.entities.update({old: ("Neri", []), new: ("Neri", [])})
    source = wav_file(rig.root / "bell.wav", 256)
    eq("seed successful speech conversion", engine.sync(rig.root).errors, ())
    saved = (rig.root / "bell.wav.md").read_bytes()
    previous_doc = rig.index.documents["bell.wav.md"]
    includes("seed grounded entity fact", (rig.root / "_Neri.md").read_text(encoding="utf-8"), old)

    wav_file(source, 512)
    rig.models.fail_speech = True
    rig.note("unrelated.md", "An unrelated addition.")
    failed = engine.sync(rig.root)
    eq("conversion failure does not block unrelated source", (failed.created, failed.updated), (("unrelated.md",), ()))
    includes("report failed audio source", {(issue.path, issue.step) for issue in failed.errors}, (source.name, "convert"))
    eq("old converted companion preserved", (rig.root / "bell.wav.md").read_bytes(), saved)
    eq("old indexed text preserved", rig.index.documents["bell.wav.md"], previous_doc)
    includes("old entity fact preserved on conversion failure", (rig.root / "_Neri.md").read_text(encoding="utf-8"), old)
    eq("failed audio remains changed", engine.status(rig.root).scan.changed, (source.name,))

    rig.models.fail_speech = False
    retry = engine.sync(rig.root)
    eq("retry commits new conversion", (retry.updated, retry.errors), ((source.name,), ()))
    entity = (rig.root / "_Neri.md").read_text(encoding="utf-8")
    includes("updated entity fact", entity, new)
    eq("stale entity fact removed after successful conversion", old in entity, False)


def test_sync_does_not_commit_a_source_edited_during_processing(engine, rig):
    path = rig.note("race.md", "The snapshot text.")

    def rewrite_during_extraction(user):
        includes("first extraction sees snapshot", user, "The snapshot text.")
        path.write_text("The source changed while the model was processing.", encoding="utf-8")
        rig.models.extract_hook = None

    rig.models.extract_hook = rewrite_during_extraction
    engine.sync(rig.root)
    status = engine.status(rig.root).scan
    eq("concurrent edit must remain pending after first sync", (status.new, status.stale), ((path.name,), True))
    eq("second sync processes new bytes", engine.sync(rig.root).errors, ())
    includes("published content after retry", rig.index.documents[path.name].text, "changed while the model")
    eq("second sync clears stale", engine.status(rig.root).scan.stale, False)


def test_status_reports_alias_proposals_but_never_overwrites_edited_aliases(engine, rig):
    first = "Neri, the Keeper, filed a note."
    second = "Neri, the Warden, filed a note."
    rig.models.entities.update({first: ("Neri", ["Keeper"]), second: ("Neri", ["Warden"])})
    rig.note("entry.md", first)
    eq("seed generated aliases", engine.sync(rig.root).errors, ())
    aliases = rig.root / "_aliases.md"
    original = aliases.read_bytes()
    includes("seed editable alias row", original, b"- Neri: Keeper")
    user_version = original.replace(b"- Neri: Keeper", b"- Neri: Curator")
    aliases.write_bytes(user_version)
    rig.note("entry.md", second)
    eq("extract a newly discovered alias after user edit", engine.sync(rig.root).errors, ())
    eq("edited aliases are authoritative and immutable", aliases.read_bytes(), user_version)
    previous = list(rig.models.events)
    includes("read-only status pending alias", engine.status(rig.root).pending_aliases, "_aliases.md: Neri: Warden")
    eq("pending alias computation borrows no models", rig.models.events, previous)
