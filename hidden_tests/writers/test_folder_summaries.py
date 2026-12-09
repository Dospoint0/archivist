"""Folder summaries (D7, D14, D99, S-9): naming, fallbacks, root, Contents list."""

from __future__ import annotations

from writers_helpers import (
    W, assert_only_manifest_files_changed, body_of, check, check_true, section_lines, split_generated,
    wikilinks,
)


def summaries_by_folder(v) -> dict[str, str]:
    return {e.sources[0] if e.sources else None: e.path for e in v.manifest().entries() if e.kind == "folder_summary"}


def norm(target: str) -> str:
    return target[:-3] if target.endswith(".md") else target


def contents_targets(text: str) -> list[str]:
    lines = section_lines(body_of(text), "## Contents")
    for ln in lines:
        if not ln.startswith("- [["):
            check("every Contents line is '- [[…]]'", text, "- [[...]]", ln)
    return [norm(wikilinks(ln)[0][0]) for ln in lines]


def build(v):
    v.put("a.md", "root note\n")
    v.put("Campaign/s1.md", "one\n")
    v.put("Campaign/s2.md", "two\n")
    v.put("Campaign/s10.md", "ten\n")
    v.put("Campaign/map.pdf", b"%PDF fake")
    v.put("Campaign/sub/x.md", "x\n")


def test_every_folder_gets_a_summary_named_after_it(v):
    build(v)
    run = v.sync(summaries=[W().FolderSummary(folder="Campaign", text="Two sessions and a map.", model="sum-1")])
    check("folder summary paths (D14, S-9 root = root folder name)", "vault/{a.md, Campaign/…, Campaign/sub/…}",
          {"": "vault.md", "Campaign": "Campaign/Campaign.md", "Campaign/sub": "Campaign/sub/sub.md"},
          summaries_by_folder(v))
    for path in ("vault.md", "Campaign/Campaign.md", "Campaign/sub/sub.md"):
        header, _ = split_generated(v.read(path))
        check("header marker", path, "folder_summary", header.get("archivist"))
    assert_only_manifest_files_changed(run)


def test_summary_layout_and_contents(v):
    build(v)
    v.sync(summaries=[W().FolderSummary(folder="Campaign", text="Two sessions and a map.", model="sum-1")])
    text = v.read("Campaign/Campaign.md")
    header, rest = split_generated(text)
    check("model of the summary (FolderSummary.model)", "Campaign", "sum-1", header.get("model"))
    check_true("title is the folder name", rest, "# Campaign" in rest, "'# Campaign'", rest)
    body = body_of(text)
    check("summary text first, then ## Contents (D99)", body,
          "Two sessions and a map.\n\n## Contents\n\n", body[: body.index("## Contents") + len("## Contents\n\n")])
    check("Contents: notes and subfolder summary, natural order by display",
          "Campaign/{s1,s2,s10}.md, map.pdf, sub/",
          ["Campaign/map.pdf", "Campaign/s1", "Campaign/s2", "Campaign/s10", "Campaign/sub/sub"],
          contents_targets(text))


def test_root_contents_and_title(v):
    build(v)
    v.sync()
    text = v.read("vault.md")
    _, rest = split_generated(text)
    check_true("root title is the root folder name", rest, "# vault" in rest, "'# vault'", rest)
    check("root Contents (order-free: case order of natural sort unspecified)", "vault/",
          ["Campaign/Campaign", "a"], sorted(contents_targets(text)))
    check("root manifest sources", "vault.md", ("",), tuple(v.entry("vault.md").sources))
    check("Campaign manifest sources", "Campaign/Campaign.md", ("Campaign",),
          tuple(v.entry("Campaign/Campaign.md").sources))


def test_contents_excludes_generated_files(v):
    from writers_helpers import ent, fact, result

    v.put("Campaign/s1.md", "x\n")
    v.sync(put=[result("Campaign/s1.md", [ent("Grimble", aliases=("Grim",))],
                       [fact("Grimble", "Campaign/s1.md", "2026-01-01", "G.")])])
    v.sync()  # second pass sees the generated files on disk
    check("Contents lists only the note, no companion/entity/aliases/summary", "Campaign/",
          ["Campaign/s1"], contents_targets(v.read("Campaign/Campaign.md")))


def test_summary_text_kept_when_not_given(v):
    build(v)
    v.sync(summaries=[W().FolderSummary(folder="Campaign", text="Saved summary.", model="sum-1")])
    v.sync()
    body = body_of(v.read("Campaign/Campaign.md"))
    check_true("saved summary text reused", body, body.startswith("Saved summary.\n"), "starts 'Saved summary.'", body)


def test_underscore_fallback(v):
    user = b"user's own folder note\n"
    v.put("Campaign/Campaign.md", user)
    v.put("Campaign/s1.md", "x\n")
    run = v.sync()
    check("fallback _foldername.md (D14)", "user Campaign/Campaign.md", "Campaign/_Campaign.md",
          summaries_by_folder(v).get("Campaign"))
    check("user folder note untouched", "Campaign/Campaign.md", user, (v.root / "Campaign/Campaign.md").read_bytes())
    check("the user folder note is listed in Contents", "Campaign/",
          ["Campaign/Campaign", "Campaign/s1"], sorted(contents_targets(v.read("Campaign/_Campaign.md"))))
    assert_only_manifest_files_changed(run)


def test_double_underscore_when_both_taken(v):
    v.put("Campaign/Campaign.md", "u1\n")
    v.put("Campaign/_Campaign.md", "u2\n")
    v.sync()
    check("both names taken -> __foldername.md (S-9)", "user Campaign.md and _Campaign.md",
          "Campaign/__Campaign.md", summaries_by_folder(v).get("Campaign"))
    check("user files untouched", "Campaign/*", (b"u1\n", b"u2\n"),
          ((v.root / "Campaign/Campaign.md").read_bytes(), (v.root / "Campaign/_Campaign.md").read_bytes()))


def test_root_fallback(tmp_path):
    from writers_helpers import Vault

    v = Vault(tmp_path, name="My Notes")
    v.put("My Notes.md", "user root note\n")
    v.sync()
    check("root summary fallback", "user 'My Notes.md'", "_My Notes.md", summaries_by_folder(v).get(""))
    check("user root note untouched", "My Notes.md", b"user root note\n", (v.root / "My Notes.md").read_bytes())


def test_hidden_folder_gets_no_summary(v):
    v.put(".obsidian/conf.md", "hidden\n")
    v.put("a.md", "x\n")
    run = v.sync()
    check("nothing written in a hidden folder", ".obsidian/",
          [], [p for p in run.after if p.startswith(".obsidian/") and p != ".obsidian/conf.md"])
    check("root Contents excludes hidden items", "vault/", ["a"], contents_targets(v.read("vault.md")))
