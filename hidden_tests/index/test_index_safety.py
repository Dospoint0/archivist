"""File and network safety of archivist.index (index.md intro, P-94; D6, D22):
nothing is written outside data_dir, the vault is never touched, no network."""

from __future__ import annotations

import socket
import tempfile

from index_helpers import (  # noqa: F401  (fixtures)
    FakeProfile,
    chunk,
    doc,
    expect_eq,
    expect_true,
    ix,
    opened,
    snapshot,
)


def test_nothing_written_outside_data_dir_and_no_network(tmp_path, monkeypatch):
    ix()  # module import side effects (library caches) are not counted; runtime calls are
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "note.md").write_text("# Tavern\n\nZorblax pours ale.\n", encoding="utf-8")
    data = tmp_path / "appdata" / "archivist" / "index"
    data.mkdir(parents=True)
    watched = {}
    for name in ("home", "cwd", "tmp", "xdg_cache", "xdg_data", "xdg_config", "xdg_state"):
        p = tmp_path / name
        p.mkdir()
        watched[name] = p
    monkeypatch.setenv("HOME", str(watched["home"]))
    monkeypatch.setenv("XDG_CACHE_HOME", str(watched["xdg_cache"]))
    monkeypatch.setenv("XDG_DATA_HOME", str(watched["xdg_data"]))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(watched["xdg_config"]))
    monkeypatch.setenv("XDG_STATE_HOME", str(watched["xdg_state"]))
    monkeypatch.setenv("TMPDIR", str(watched["tmp"]))
    monkeypatch.setattr(tempfile, "tempdir", str(watched["tmp"]))
    monkeypatch.chdir(watched["cwd"])

    attempts: list[object] = []

    def no_connect(self, address, *a, **k):  # noqa: ANN001
        attempts.append(address)
        raise OSError("network disabled in index tests")

    monkeypatch.setattr(socket.socket, "connect", no_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", no_connect)

    outside_before = {k: v for k, v in snapshot(tmp_path).items()
                      if not k.startswith("appdata/archivist/index")}

    profile = FakeProfile()
    text = (vault / "note.md").read_text(encoding="utf-8")
    d = doc("note.md", text, targets=("other.md",))
    with opened(data, profile) as idx:
        idx.update([d, doc("other.md", "Plain other note.\n")], [])
        idx.hybrid("Zorblax", limit=3)
        idx.neighbors(["note.md"])
        idx.chunks_for(["note.md"])
        idx.update([], ["other.md"])
    with opened(data, profile) as idx:
        idx.hybrid("ale", limit=3)
    chunk(d, profile)

    outside_after = {k: v for k, v in snapshot(tmp_path).items()
                     if not k.startswith("appdata/archivist/index")}
    added = sorted(set(outside_after) - set(outside_before))
    removed = sorted(set(outside_before) - set(outside_after))
    changed = sorted(k for k in outside_before
                     if k in outside_after and outside_before[k] != outside_after[k])
    expect_eq(("paths under tmp_path outside data_dir", str(data)),
              {"added": [], "removed": [], "changed": []},
              {"added": added, "removed": removed, "changed": changed})
    expect_true(str(data), "index wrote something into data_dir", len(snapshot(data)) > 0,
                snapshot(data))
    expect_eq("network connection attempts", [], attempts)
