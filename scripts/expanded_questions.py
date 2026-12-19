"""Reconstruct the frozen offline SQuAD and public-domain book sample.

Index: BOOKS, squad, freeze, dataset.
"""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path("tests/tmp/expanded")
DIGEST = "2fe03409aa3ec1a3e1497f3a512cef3669529b91692232976985166e95455516"

# Gutenberg ID -> manually anchored questions, one-based lines and exact reference strings.
BOOKS = {
    '1342': [
        ('What annual income was reported for Mr Darcy on entering the assembly?', 1020, 'ten thousand a year'),
        ('About how old was the eldest Lucas daughter when introduced as Elizabeth’s intimate friend?', 1294, 'twenty-seven'),
        ('What separated the garden of Mr Collins’s humble abode from Rosings Park?', 3195, 'a lane'),
        ('How far was the supposedly easy distance from Charlotte’s family and friends?', 7167, 'nearly fifty miles')],
    '1661': [
        ('How much weight did Holmes first estimate Watson had put on since their last meeting?', 120, 'seven and a half pounds'),
        ('What fee was offered to the engineer for a night’s work?', 8203, 'fifty guineas'),
        ('What was the profession of John Horner in the Hotel Cosmopolitan jewel robbery report?', 6134, 'plumber'),
        ('Who gave evidence as upper-attendant in the blue carbuncle case?', 6137, 'James Ryder')],
    '2701': [
        ('How much silver did Queequeg take from his tobacco wallet before dividing it?', 2698, 'thirty dollars'),
        ('Which cousin did the landlord of the Spouter-Inn recommend?', 3123, 'Hosea Hussey'),
        ('What reward did Ahab offer whoever raised the white whale?', 6735, 'gold ounce'),
        ('How many holes did the white-headed whale have in his starboard fluke?', 6733, 'three')],
    '84': [
        ('How old was Victor when his parents resolved to send him to university?', 1032, 'seventeen'),
        ('Which university was Victor to attend at seventeen?', 1033, 'Ingolstadt'),
        ('How tall did the creator resolve to make his gigantic human being?', 1419, 'eight feet'),
        ('In which month did the creature first open its eye on a dreary night?', 1523, 'November')]
}


def squad(article, split, rng):
    """In one article and seeded RNG. Out full text and cases with verified absolute offsets."""
    text = ""
    positive, negative = [], []
    for paragraph in article["paragraphs"]:
        start = len(text)
        text += paragraph["context"] + "\n\n"
        for qa in paragraph["qas"]:
            refs = []
            for answer in qa["answers"]:
                x = start + answer["answer_start"]
                y = x + len(answer["text"])
                if text[x:y] != answer["text"]:
                    raise ValueError(qa["id"])
                if [x, y] not in refs:
                    refs.append([x, y])
            pool = negative if qa["is_impossible"] else positive
            pool.append((qa["question"], refs))
    selected = rng.sample(positive, 8)
    rows = [(q, [refs]) for q, refs in selected[:6]]
    rows.append((selected[6][0] + "\n" + selected[7][0], [selected[6][1], selected[7][1]]))
    rows.append((rng.choice(negative)[0], []))
    return text, [dict(file=article["title"], q=q, f=facts, split=split) for q, facts in rows]


def freeze():
    """In local downloads. Out JSON bytes with deterministic splits, including normalized book newlines."""
    docs, cases = {}, []
    rng = random.Random(418)
    for i, article in enumerate(json.loads((ROOT / "dev.json").read_bytes())["data"]):
        text, rows = squad(article, "validation" if i % 5 == 4 else "dev", rng)
        docs[article["title"]] = text
        cases.extend(rows)
    for key, items in BOOKS.items():
        text = (ROOT / f"{key}.txt").read_text(encoding="utf-8")
        docs[key] = text
        lines = text.splitlines(keepends=True)
        split = "validation" if key in ("84", "2701") else "dev"
        for question, n, answer in items:
            x = sum(map(len, lines[:n-1])) + lines[n-1].index(answer)
            cases.append(dict(file=key, q=question, f=[[[x, x + len(answer)]]], split=split))
    return json.dumps([docs, cases], ensure_ascii=False).encode()


def dataset():
    """In local downloads. Out verified sources and labels, rejecting upstream text drift."""
    raw = freeze()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Expanded fixture digest mismatch")
    return json.loads(raw)
