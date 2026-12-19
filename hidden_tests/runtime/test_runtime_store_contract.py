"""Black-box CAT-5 tests with synthetic bytes and a never-network transport."""

import fcntl
import socket
from concurrent.futures import Future
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import pytest
from pydantic import ValidationError

from archivist.catalog import Artifact
from archivist.runtime import (
    DEV_DOWNLOAD_CAP_BYTES,
    DownloadConsent,
    DownloadPlan,
    ModelSetupError,
    ModelStore,
    VerifiedArtifact,
    download_models,
    plan_downloads,
    resolve_model_store,
    verify_model_files,
)


CAP = 30_000_000_000
HEADER = "| File | Source | Size (bytes) | Purpose |\n| --- | --- | --- | --- |\n"
PURPOSE = "offline contract fixture"


def expect(case, expected, actual):
    assert actual == expected, f"input={case!r}; expected={expected!r}; actual={actual!r}"


def raises(case, expected, call):
    try:
        result = call()
    except Exception as exc:
        assert isinstance(exc, expected), (
            f"input={case!r}; expected={expected.__name__}; actual={exc!r}"
        )
        return exc
    pytest.fail(f"input={case!r}; expected={expected.__name__}; actual=returned {result!r}")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    calls = []

    def blocked(*args, **kwargs):
        calls.append((args, kwargs))
        raise OSError("CAT-5 tests prohibit socket network I/O")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    yield
    expect("all CAT-5 calls, including rejects", [], calls)


@pytest.fixture
def scratch():
    root = Path(__file__).resolve().parents[2] / "tests" / "tmp"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="runtime-contract-", dir=root) as directory:
        yield Path(directory)


def make_artifact(path, data=b"fake", **changes):
    fields = dict(
        path=path,
        url=f"https://huggingface.co/example/model/resolve/{'a' * 40}/synthetic.bin",
        size_bytes=len(data),
        sha256=f"sha256:{sha256(data).hexdigest()}",
    )
    fields.update(changes)
    return Artifact(**fields)


def write_file(root, path, data):
    dest = root / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


def app_store(scratch):
    return resolve_model_store(scratch / "appdata")


def dev_store(scratch, ledger=HEADER):
    fake_repo = scratch / "fixture-repository"
    models = fake_repo / "models"
    models.mkdir(parents=True)
    if ledger is not None:
        (models / "DOWNLOADS.md").write_text(ledger, encoding="utf-8")
    return resolve_model_store(scratch / "ignored-app-data", dev_repo_root=fake_repo)


def row(path, url, n, purpose):
    cells = [str(value).replace("|", r"\|") for value in (path, url, n, purpose)]
    return f"| {' | '.join(cells)} |\n"


def plan_for(store, *files):
    return plan_downloads(store, files, purpose=PURPOSE)


def transfer(plan, transport):
    return download_models(plan, DownloadConsent(plan=plan, approved=True), transport=transport)


class FakeTransport:
    def __init__(self, chunks=()):
        self.chunks = chunks
        self.calls = []

    def __call__(self, url):
        self.calls.append(url)
        return iter(self.chunks)


@pytest.mark.parametrize(("field", "bad"), [
    ("path", "../escape.bin"), ("path", "/absolute.bin"), ("path", "x\\y.bin"),
    ("path", "x/./y.bin"), ("path", "x//y.bin"),
    ("url", "http://huggingface.co/example/model/resolve/" + "a" * 40 + "/synthetic.bin"),
    ("url", "https://huggingface.co/example/model/resolve/main/synthetic.bin"),
    ("url", "https://user:token@huggingface.co/example/model/resolve/" + "a" * 40 + "/synthetic.bin"),
    ("url", "https://example.invalid/example/model/resolve/" + "a" * 40 + "/synthetic.bin"),
    ("sha256", "sha256:" + "A" * 64), ("sha256", "a" * 64),
    ("size_bytes", 0), ("size_bytes", "4"), ("size_bytes", True),
])
def test_artifact_requires_safe_normalized_path_pinned_source_and_strict_digest_size(field, bad):
    if field == "path":
        factory = lambda: make_artifact(bad)
    else:
        factory = lambda: make_artifact("fixture.bin", **{field: bad})
    raises((field, bad), ValidationError, factory)


def test_store_and_plan_records_reject_coercion_invalid_contents_and_mutation(scratch):
    store = app_store(scratch)
    a, z = make_artifact("a.bin"), make_artifact("z.bin")
    sums = a.size_bytes + z.size_bytes
    raises("str store root", ValidationError, lambda: ModelStore(root=str(store.root), mode="app_data"))
    raises("unknown store mode", ValidationError, lambda: ModelStore(root=store.root, mode="other"))
    for files, total, purpose in (
        ([a, z], sums, PURPOSE), ((a, z), str(sums), PURPOSE), ((a, z), sums + 1, PURPOSE),
        ((z, a), sums, PURPOSE), ((a, a), a.size_bytes * 2, PURPOSE),
        ((a,), a.size_bytes, ""), ((a,), a.size_bytes, " padded"), ((a,), a.size_bytes, "padded "),
        ((a,), a.size_bytes, "two\nlines"),
    ):
        raises((files, total, purpose), ValidationError,
               lambda: DownloadPlan(store=store, files=files, total_bytes=total, purpose=purpose))
    plan = plan_for(store, a, z)
    raises("truthy non-bool approval", ValidationError, lambda: DownloadConsent(plan=plan, approved=1))
    raises("extra field not accepted", ValidationError, lambda: DownloadConsent(plan=plan, approved=True, extra=1))
    raises("frozen download plan", ValidationError, lambda: setattr(plan, "purpose", "new purpose"))


def test_store_resolution_respects_explicit_paths_and_does_not_create_roots(scratch, monkeypatch):
    app_data = scratch / "appdata"
    outside = scratch / "existing-override"
    outside.mkdir()
    monkeypatch.setenv("ARCHIVIST_MODELS_DIR", str(outside))
    default = resolve_model_store(app_data)
    expect("caller did not pass environment override", (app_data / "models", "app_data"), (default.root, default.mode))
    expect("resolving app_data is side-effect free", False, app_data.exists())
    offline = resolve_model_store(app_data, override=outside)
    expect("explicit existing override", (outside, "predownloaded"), (offline.root, offline.mode))
    developer = dev_store(scratch)
    repo = developer.root.parent
    subdir = developer.root / "candidate"
    subdir.mkdir()
    dev_offline = resolve_model_store(app_data, dev_repo_root=repo, override=subdir)
    expect("developer store root", (repo / "models", "developer_repo"), (developer.root, developer.mode))
    expect("inside-store developer override", (subdir, "predownloaded"), (dev_offline.root, dev_offline.mode))
    escape = developer.root / "link-out"
    escape.symlink_to(outside, target_is_directory=True)
    for kwargs in (
        {"override": scratch / "missing"}, {"override": Path("relative")},
        {"dev_repo_root": scratch / "missing-repo"}, {"dev_repo_root": Path("relative")},
        {"dev_repo_root": repo, "override": outside}, {"dev_repo_root": repo, "override": escape},
    ):
        raises(kwargs, ModelSetupError, lambda: resolve_model_store(app_data, **kwargs))
    raises("relative app_data", ModelSetupError, lambda: resolve_model_store(Path("relative")))
    expect("failed locations never fall back", False, app_data.exists())


def test_dev_models_directory_must_be_real(scratch):
    outside = scratch / "outsider"
    outside.mkdir()
    repo = scratch / "repo"
    repo.mkdir()
    (repo / "models").symlink_to(outside, target_is_directory=True)
    raises(repo / "models", ModelSetupError, lambda: resolve_model_store(scratch / "app-data", dev_repo_root=repo))
    expect("rejected symlink root", [], list(outside.iterdir()))


def test_verify_aggregates_missing_size_digest_nonregular_and_escape_errors(scratch):
    store = app_store(scratch)
    missing, short, corrupt, directory, escaped = (make_artifact(name) for name in (
        "missing.bin", "short.bin", "corrupt.bin", "directory.bin", "escaped.bin",
    ))
    write_file(store.root, short.path, b"x")
    write_file(store.root, corrupt.path, b"same")
    (store.root / directory.path).mkdir()
    outside_file = write_file(scratch, "outside.bin", b"fake")
    (store.root / escaped.path).symlink_to(outside_file)
    files = (missing, short, corrupt, directory, escaped)
    error = raises(tuple(item.path for item in files), ModelSetupError, lambda: verify_model_files(store, files))
    expect("aggregate error includes every bad path", [], [item.path for item in files if item.path not in str(error)])
    expect("outside fixture unchanged", b"fake", outside_file.read_bytes())


def test_verify_reuses_alias_inside_store_deduplicates_and_preserves_input_order(scratch):
    store = app_store(scratch)
    z, a = make_artifact("z.bin"), make_artifact("a.bin", b"aux")
    contents = write_file(store.root, "backing-weights", b"fake")
    (store.root / z.path).symlink_to(contents)
    write_file(store.root, a.path, b"aux")
    result = verify_model_files(store, (z, a, z))
    expect("verify valid inside symlink plus exact duplicate", (
        VerifiedArtifact(artifact=z, local_path=store.root / z.path),
        VerifiedArtifact(artifact=a, local_path=store.root / a.path),
    ), result)
    expect("valid files plan no transfer", (), plan_for(store, z, a, z).files)


@pytest.mark.parametrize("paths", [("Same.gguf", "same.gguf"), ("Å.bin", "å.bin"), ("alias.bin", "alias.bin")])
def test_verify_and_plan_reject_aliases_or_conflicting_file_records(scratch, paths):
    store = app_store(scratch)
    first, second = make_artifact(paths[0]), make_artifact(paths[1], b"different bytes")
    raises(paths, ValueError, lambda: verify_model_files(store, (first, second)))
    raises(paths, ValueError, lambda: plan_for(store, first, second))
    expect("invalid request never creates root", False, store.root.exists())


def test_plan_lists_only_missing_or_invalid_paths_in_sorted_order_without_writes(scratch):
    store = app_store(scratch)
    z, good, a = make_artifact("z.bin"), make_artifact("m.bin", b"okay"), make_artifact("a.bin", b"expected")
    initial = plan_for(store, z, good, a, a)
    expect("absent root, unsorted duplicates", (a, good, z), initial.files)
    expect("uncached appdata is untouched", False, store.root.exists())
    write_file(store.root, good.path, b"okay")
    bad = write_file(store.root, a.path, b"mismatch")
    planned = plan_for(store, z, good, a, a)
    expect("valid m.bin omitted; same-size wrong-hash a.bin included", (a, z), planned.files)
    expect("total exact bytes", a.size_bytes + z.size_bytes, planned.total_bytes)
    expect("plan leaves corrupt file alone", b"mismatch", bad.read_bytes())
    expect("read-only planner did not stage or lock", [a.path, good.path], sorted(item.name for item in store.root.iterdir()))


def test_predownloaded_override_verifies_locally_and_forbids_transfers(scratch):
    override = scratch / "offline"
    override.mkdir()
    store = resolve_model_store(scratch / "ignored", override=override)
    item = make_artifact("cached.bin")
    error = raises("missing predownloaded file", ModelSetupError, lambda: plan_for(store, item))
    expect("offline missing diagnostic includes path", True, item.path in str(error))
    fake = FakeTransport((b"fake",))
    handcrafted = DownloadPlan(store=store, files=(item,), total_bytes=item.size_bytes, purpose=PURPOSE)
    raises("consented nonempty predownloaded plan", ModelSetupError, lambda: transfer(handcrafted, fake))
    expect("override neither opened transport nor written", ([], []), (fake.calls, list(override.iterdir())))
    local = write_file(override, item.path, b"fake")
    expect("reuse existing override", (VerifiedArtifact(artifact=item, local_path=local),), verify_model_files(store, (item,)))
    empty = plan_for(store, item)
    expect("fully verified offline override needs no download", (), empty.files)
    before = list(override.iterdir())
    expect("empty plan short-circuits mismatched consent", (), download_models(
        empty, DownloadConsent(plan=handcrafted, approved=False), transport=fake,
    ))
    expect("empty plan is read-only and offline", ([], before), (fake.calls, list(override.iterdir())))


@pytest.mark.parametrize("mismatch", ["declined", "purpose", "destination", "manifest", "stale-local-state"])
def test_consent_requires_affirmative_exact_current_plan(scratch, mismatch):
    store = app_store(scratch)
    item = make_artifact("approved.bin")
    plan = plan_for(store, item)
    approved_plan = plan
    if mismatch == "purpose":
        approved_plan = plan_downloads(store, (item,), purpose="different purpose")
    elif mismatch == "destination":
        approved_plan = plan_for(resolve_model_store(scratch / "elsewhere"), item)
    elif mismatch == "manifest":
        approved_plan = plan_for(store, make_artifact(item.path, b"different metadata"))
    elif mismatch == "stale-local-state":
        write_file(store.root, item.path, b"fake")
    fake = FakeTransport((b"fake",))
    consent = DownloadConsent(plan=approved_plan, approved=mismatch != "declined")
    raises(mismatch, ModelSetupError, lambda: download_models(plan, consent, transport=fake))
    target = store.root / item.path
    expect(mismatch, [], fake.calls)
    expect(mismatch, b"fake" if mismatch == "stale-local-state" else None, target.read_bytes() if target.exists() else None)


def test_empty_plan_does_not_create_root_and_contended_lock_blocks_nonempty_plan(scratch):
    store = app_store(scratch)
    empty = plan_for(store)
    fake = FakeTransport()
    expect("empty plan, declined consent", (), download_models(
        empty, DownloadConsent(plan=empty, approved=False), transport=fake,
    ))
    expect("empty plan never creates store", False, store.root.exists())
    item = make_artifact("busy.bin")
    plan = plan_for(store, item)
    lock = write_file(store.root, ".download.lock", b"")
    # In a daemon thread so a failing implementation that waits is bounded.
    result = Future()

    def attempt():
        try:
            outcome = transfer(plan, fake)
        except BaseException as exc:
            result.set_exception(exc)
        else:
            result.set_result(outcome)

    with lock.open("rb") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        thread = Thread(target=attempt, daemon=True)
        thread.start()
        try:
            raises("held lock returns without waiting", ModelSetupError, lambda: result.result(timeout=2))
        finally:
            fcntl.flock(held, fcntl.LOCK_UN)
            thread.join(timeout=2)
    expect("lock contention has no transfer", [], fake.calls)
    expect("lock contention does not publish", False, (store.root / item.path).exists())


@pytest.mark.parametrize("failure", ["same-size-corrupt", "short", "oversize", "transport-error"])
def test_failed_transfer_preserves_published_files_and_cleans_staging(scratch, failure):
    store = app_store(scratch)
    a = make_artifact("pack/a.bin", b"abcd")
    z = make_artifact("pack/z.bin", b"1234", url=a.url.replace("synthetic.bin", "aux.bin"))
    plan = plan_for(store, z, a)
    seen = []
    closed = []

    def fake(url):
        seen.append(url)
        try:
            if url == a.url:
                yield b"ab"
                # A partially received first blob must not appear at its final path.
                expect("mid-stream a.bin", False, (store.root / a.path).exists())
                yield b"cd"
            elif failure == "same-size-corrupt":
                yield b"xxxx"
            elif failure == "short":
                yield b"12"
            elif failure == "oversize":
                yield b"12345"
                seen.append("read beyond declared size")
            else:
                yield b"1"
                raise OSError("synthetic transport failure")
        finally:
            closed.append(url)

    raises(failure, ModelSetupError, lambda: transfer(plan, fake))
    expect(failure, [a.url, z.url], seen)
    expect(f"{failure}: close streaming iterators", [a.url, z.url], closed)
    expect(f"{failure}: already verified file remains", b"abcd", (store.root / a.path).read_bytes())
    expect(f"{failure}: no invalid publication", False, (store.root / z.path).exists())
    expect(f"{failure}: no failed staging entries", [], list((store.root / ".staging").iterdir()))
    retry = plan_for(store, a, z)
    expect(f"{failure}: retry plans only unpublished file", (z,), retry.files)
    ok = FakeTransport((b"12", b"34"))
    verified = transfer(retry, ok)
    expect("retry download returns only transfer plan files", (VerifiedArtifact(artifact=z, local_path=store.root / z.path),), verified)
    expect("full local set can now be verified", (a, z), tuple(file.artifact for file in verify_model_files(store, (a, z))))


@pytest.mark.parametrize("failure", ["parent-symlink", "staging-symlink", "parent-file"])
def test_scope_conflicts_do_not_modify_outside_objects(scratch, failure):
    store = app_store(scratch)
    outside = scratch / "unrelated"
    sentinel = write_file(outside, "victim.bin", b"unchanged")
    dest = make_artifact("pack/victim.bin")
    plan = plan_for(store, dest)
    store.root.mkdir(parents=True)
    if failure == "parent-symlink":
        (store.root / "pack").symlink_to(outside, target_is_directory=True)
    elif failure == "staging-symlink":
        (store.root / ".staging").symlink_to(outside, target_is_directory=True)
    else:
        write_file(store.root, "pack", b"a regular file")
    fake = FakeTransport((b"fake",))
    raises(failure, ModelSetupError, lambda: transfer(plan, fake))
    expect(failure, b"unchanged", sentinel.read_bytes())
    expect(failure, ["victim.bin"], sorted(path.name for path in outside.iterdir()))
    expect(failure, [], fake.calls)


def test_developer_reserves_before_transfer_and_reuses_identical_row_at_exact_cap(scratch):
    expect("developer decimal cap", CAP, DEV_DOWNLOAD_CAP_BYTES)
    candidate = make_artifact("nested/candidate.bin", b"demo")
    tracked = make_artifact("tracked.bin", b"old")
    pending_size = CAP - candidate.size_bytes - tracked.size_bytes - 2
    original = "# Synthetic reservations\n\n" + HEADER + (
        row("pending.bin", tracked.url, pending_size, "prior run")
        + row(tracked.path, tracked.url, tracked.size_bytes, "already acquired")
    )
    store = dev_store(scratch, original + "\n\n")
    write_file(store.root, tracked.path, b"old")
    write_file(store.root, "untracked.bin", b"xx")
    # Lock files are excluded from the accounting, even if they occupy bytes.
    write_file(store.root, ".gpu.lock", b"excluded")
    write_file(store.root, ".download.lock", b"excluded")
    planned = plan_downloads(store, (candidate, tracked), purpose="bench | reference")
    expect("already verified tracked artifact not reserved again", (candidate,), planned.files)
    ledger = store.root / "DOWNLOADS.md"
    reservation = row(candidate.path, candidate.url, candidate.size_bytes, planned.purpose)
    observed = []

    def truncated(url):
        observed.append((url, ledger.read_text(encoding="utf-8")))
        return iter((b"de",))

    raises("failed transport after reservation", ModelSetupError, lambda: transfer(planned, truncated))
    expect("reserve batch before transport", [(candidate.url, original + reservation)], [
        (url, text.rstrip("\n") + "\n") for url, text in observed
    ])
    reserved = ledger.read_bytes()
    expect("failed row kept", True, reservation.encode() in reserved)
    succeeded = FakeTransport((b"demo",))
    expect("retry at exact cap with same row", (candidate,), tuple(item.artifact for item in transfer(planned, succeeded)))
    expect("retry does not duplicate the row", reserved, ledger.read_bytes())
    expect("one retry transport", [candidate.url], succeeded.calls)


@pytest.mark.parametrize("untracked_path", ["untracked.bin", ".staging/leftover.bin", "prior.bin"])
def test_developer_cap_counts_untracked_and_unmatched_bytes_before_transfer(scratch, untracked_path):
    candidate = make_artifact("candidate.bin", b"demo")
    saved = HEADER + row("prior.bin", candidate.url, CAP - candidate.size_bytes, "existing reservation")
    store = dev_store(scratch, saved)
    write_file(store.root, untracked_path, b"x")
    fake = FakeTransport((b"demo",))
    raises(untracked_path, ModelSetupError, lambda: transfer(plan_for(store, candidate), fake))
    expect("blocked cap: no new row", saved, (store.root / "DOWNLOADS.md").read_text(encoding="utf-8"))
    expect("blocked cap: no transfer or model publication", ([], False), (fake.calls, (store.root / candidate.path).exists()))


@pytest.mark.parametrize("broken", [
    None, "| wrong header |\n", HEADER + "footer\n",
    HEADER + "| ../escape.bin | https://example.invalid/model.bin | 4 | unsafe |\n",
    HEADER + "| fixture.bin | no-host | 4 | unsafe |\n",
    HEADER + "| fixture.bin | https://example.invalid/model.bin | -1 | ambiguous |\n",
])
def test_developer_ledger_malformed_or_missing_hard_stops(scratch, broken):
    store = dev_store(scratch, broken)
    candidate = make_artifact("candidate.bin", b"demo")
    fake = FakeTransport((b"demo",))
    raises(broken, ModelSetupError, lambda: transfer(plan_for(store, candidate), fake))
    ledger = store.root / "DOWNLOADS.md"
    expect(broken, broken, ledger.read_text(encoding="utf-8") if ledger.exists() else None)
    expect(broken, ([], False), (fake.calls, (store.root / candidate.path).exists()))
