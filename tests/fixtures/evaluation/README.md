# Evaluation corpus snapshot

Index **only** `tests/fixtures/evaluation/vault/`. The offline reference vault has
12 chapters in `alice/` and 13 in `fairnilee/`, one Markdown note per chapter.
Paths are relative to the vault (for example, `alice/chapter-01.md`). The single
H1 in each note is the citation heading; use its literal text, without `# `.
The chapter paths and headings are stable. Quotes come from these files, not
from another edition or from the online text; physical line breaks and emphasis
markers from the source are retained.

## Source and rights acknowledgements

The following raw UTF-8 plain text downloads were acquired on 2026-12-13
without credentials or payment. The hashes cover the complete HTTP response
bodies as saved, before newline conversion or any other processing.

| Book / edition | Raw source | Bytes | Raw SHA-256 |
| --- | --- | ---: | --- |
| Lewis Carroll, *Alice’s Adventures in Wonderland*, [eBook #11](https://www.gutenberg.org/ebooks/11). Millennium Fulcrum Edition 3.0; text header: released 2008-06-27, updated 2025-06-26. Credits: Arthur DiBianca and David Widger. | [pg11.txt](https://www.gutenberg.org/cache/epub/11/pg11.txt) | 174311 | `01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e` |
| Andrew Lang, *The Gold of Fairnilee*, [eBook #21934](https://www.gutenberg.org/ebooks/21934). David Widger’s transcription; no print edition specified in this file. Text header: released 2007-06-25, updated 2016-12-17 (catalog last update: 2021-01-25). | [pg21934.txt](https://www.gutenberg.org/cache/epub/21934/pg21934.txt) | 99251 | `7650806f27af8e95d7933fbbfbe822d9b0d4c717157cacda6889c55735e3b2ab` |

Both catalog entries say “Public domain in the USA.” The chapter notes contain
only the underlying text, not the branded eBooks, Gutenberg license, or images.
Project Gutenberg is cited here only as the source; see its [license and
acknowledgement guidance](https://www.gutenberg.org/policy/license.html).
Check local rights before downloading or redistributing outside the USA; no
claim is made about other jurisdictions.

## Rebuild and verify

Normal evaluation uses the included snapshot and needs no network. To reproduce
it, run the following from the repository root. If an upstream hash differs,
stop; a live URL may serve a different revision. This checks a rebuild against
all snapshot bytes without writing into the reference vault.

```sh
set -eu
scratch=tests/tmp/evaluation-corpus
mkdir -p "$scratch"
export TMPDIR="$PWD/$scratch"
cd "$scratch"
curl -q -fsSL https://www.gutenberg.org/cache/epub/11/pg11.txt -o pg11.txt
curl -q -fsSL https://www.gutenberg.org/cache/epub/21934/pg21934.txt -o pg21934.txt
sha256sum -c <<'SHA256'
01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e  pg11.txt
7650806f27af8e95d7933fbbfbe822d9b0d4c717157cacda6889c55735e3b2ab  pg21934.txt
SHA256
python3 - <<'PY'
import re
from pathlib import Path

romans = 'I II III IV V VI VII VIII IX X XI XII XIII'.split()
books = (
    ('alice', 11, 12, r'^CHAPTER ([IVX]+)\.\n([^\n]+)\n'),
    ('fairnilee', 21934, 13, r'^CHAPTER ([IVX]+)\.(?:--_(.+)_(\.?)|_--(.+)_)\n'),
)
for book, ebook, count, pattern in books:
    text = Path(f'pg{ebook}.txt').read_text(encoding='utf-8')
    text = text.split('*** START OF THE PROJECT GUTENBERG EBOOK ', 1)[1]
    text = text.split('\n', 1)[1].split('\n*** END OF THE PROJECT GUTENBERG EBOOK ', 1)[0]
    chapters = list(re.finditer(pattern, text, flags=re.MULTILINE))
    if [chapter[1] for chapter in chapters] != romans[:count]:
        raise ValueError(f'{book}: unexpected chapter headings')
    output = Path('rebuilt') / book
    output.mkdir(parents=True, exist_ok=True)
    for i, chapter in enumerate(chapters):
        title = chapter[2] if book == 'alice' else (chapter[2] or chapter[4]) + (chapter[3] or '')
        end = chapters[i + 1].start() if i + 1 < count else len(text)
        lines = text[chapter.end():end].splitlines()
        body = '\n'.join(line for line in lines if not re.fullmatch(r'\[Illustration: .+\]', line))
        body = body.strip('\n')
        note = f'# CHAPTER {chapter[1]}. {title}\n\n{body}\n'
        (output / f'chapter-{i + 1:02}.md').write_text(note, encoding='utf-8', newline='\n')
PY
diff -ru ../../fixtures/evaluation/vault rebuilt
```

The split discards the wrapper and all pre-chapter material (including the
Alice contents and Fairnilee dedication). It removes standalone illustration
placeholders, normalizes CRLF to LF, and trims blank lines at chapter boundaries.
The H1 joins the source chapter number and title without the Fairnilee title’s
plain-text emphasis and `--` separator. The title spelling and punctuation are
otherwise as in the source, including “Fairnlee” in Fairnilee III and
“Out of fairyland” in Fairnilee X. The bodies retain all narrative text, verse,
footnotes, and edition variants, including Alice X’s bracketed alternate
verses and Fairnilee IV’s `**` track placeholders.

The snapshot ID is `1cc5271e83a1ab07f843a6a9b1698a37fc70fd0de4799f114e9dadff82fc9c0a`,
the SHA-256 of the per-file SHA-256 listing (which includes relative paths):

```sh
(cd tests/fixtures/evaluation/vault && LC_ALL=C sh -c 'sha256sum alice/chapter-*.md fairnilee/chapter-*.md' | sha256sum)
```

## Labels

`questions.jsonl` has 40 questions per book: 28 single-source, 8 cross-chapter and 4 unanswerable. Expected facts have sources with verbatim quotes, for 89 source records. `entities.jsonl` has 192 chapter-scoped entity labels (120 Alice, 72 Fairnilee). Gold entity identities are hand-labelled; the input may wrap a name or emphasize it in Markdown. These fixtures do not report model accuracy. Offline checks in `tests/test_evaluation_data.py` enforce corpus counts, coverage and verbatim question evidence.

## Opt-in mixed-media vault

Run `.venv/bin/python scripts/prepare_evaluation_media.py` from the repository root for offline text-layer PDFs, or add `--fetch-audio` to build the matching scratch vault with both verified recordings. By default the latter writes `tests/tmp/evaluation-media-mixed/`; the builder never overwrites an existing output and records `provenance.json` with hashes and source URLs. The mixed vault uses four media replacements and 21 unchanged Markdown copies. MP3s and generated PDFs are not committed.

Both LibriVox catalog pages link to the matching eBook IDs above. Each section
is a whole track. The endpoints responded to anonymous HEAD requests, and
Internet Archive metadata supplied the durations, lengths and checksums below;
no audio bytes were downloaded or listened to for this snapshot. The catalogs
mark the recordings public domain **in the USA**; verify rights locally before
downloading or redistributing elsewhere.

| Recording / section | Exact source | Archive metadata (whole file) |
| --- | --- | --- |
| [Alice, version 2](https://librivox.org/alices-adventures-in-wonderland-by-lewis-carroll-4/), Kara Shallenberg, 2010-03-18; section 01, “Down the Rabbit-Hole” (13:16) | [original VBR MP3](https://archive.org/download/alices_adventures_1003/alices_adventures_01_carroll.mp3); [metadata](https://archive.org/metadata/alices_adventures_1003) | 796.50 s; 12,744,133 bytes; SHA-1 `026ad4ed8739fec98453336dffc0111816f5613a`; MD5 `039e478da95d79231c04637337d2dcf3` |
| [Fairnilee](https://librivox.org/the-gold-of-fairnilee-by-andrew-lang/), John (LibriVox reader 6836), 2017-07-23; section 01, “I.—The Old House” (3:42) | [original 128 kbps MP3](https://archive.org/download/thegoldoffairnilee_1707_librivox/thegoldoffairnilee_01_lang_128kb.mp3); [metadata](https://archive.org/metadata/thegoldoffairnilee_1707_librivox) | 221.83 s; 3,553,996 bytes; SHA-1 `ae36165ef88eb200823ea4011cae37b2bda7ab8e`; MD5 `36961a759e4226a57500b102fc9a1a2c` |

The chapter-body reference for Alice is `alice/chapter-01.md` (“Alice was
beginning…” through “…finished off the cake.”); for Fairnilee it is
`fairnilee/chapter-01.md` (“YOU may still see…” through “…father went away.”).
These are text boundaries, not verified timecodes. Before scoring speech word
error rate, align the recording with the reference, check for wording variants,
and exclude announcements or credits not in the reference. If acquiring audio
later, opt in to downloading the exact MP3s above to repo scratch (e.g.
`tests/tmp/evaluation-corpus/media/`), check byte length and the published
checksums, and record local SHA-256 hashes. No global cache is needed.

Generate text-layer PDFs from the **entire** chapter II of each book, including
the heading text but not its Markdown `# ` prefix. These are local derivatives
of the text above, not external PDF editions:

| Planned PDF in mixed-media vault | Source Markdown and heading | Source Markdown SHA-256 |
| --- | --- | --- |
| `alice/chapter-02.pdf` | `alice/chapter-02.md` — `CHAPTER II. The Pool of Tears` | `fdc718a408b719940ee2242672929ff5681b7e72f880c9ab403c2fca70b94ef0` |
| `fairnilee/chapter-02.pdf` | `fairnilee/chapter-02.md` — `CHAPTER II. How Randal’s Father Came Home` | `7858ddfb3737d8918fd9b33c6d81b282f8eee8e021f883aa5ba97a85fc9f6c5b` |

Record the PDF generator version and output hashes when generated. To build
the mixed-media vault, copy the reference vault to repo scratch and **replace**
chapter I with its recording and chapter II with its PDF in each book. Do not
index the corresponding Markdown alongside those copies. Leave the offline
reference vault untouched and report which vault was used for each result.
