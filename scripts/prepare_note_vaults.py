"""Build nested offline note vaults with separate evidence and reasoning references.

Index: EVENTS, project, questions, background, build, save, main.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

from scripts.expanded_questions import BOOKS, dataset
from scripts.retrieval_scores import answer_key

# Activity, item, handover detail, question about the detail, practical reason for moving.
EVENTS = [
    ("bike clinic", "patch kits", "the blue pannier", "Where did we put the puncture supplies?", "the ramp was blocked"),
    ("seed swap", "seed packets", "a biscuit tin by the till", "Where should I look for the envelopes?", "rain got into the tent"),
    ("choir rehearsal", "songbooks", "the piano bench", "Where did the music end up?", "the organ was being tuned"),
    ("pottery class", "aprons", "the kiln room cupboard", "Where are the clothes protectors?", "the sink started leaking"),
    ("photo walk", "film rolls", "the fridge door", "Where did we store the film?", "the bridge closed for repairs"),
    ("book repair", "glue sticks", "the map drawer", "Where is the adhesive?", "the reading room was double booked"),
    ("lantern parade", "battery packs", "the striped crate", "Where are the power supplies?", "the route through the park flooded"),
    ("chess club", "timers", "the lost property box", "Where can I find the clocks?", "the upstairs lift broke"),
    ("bread workshop", "mixing bowls", "the drying rack", "Where were the bowls left?", "the oven failed its test"),
    ("print fair", "ink pads", "the locked stationery cart", "Where did the stamping supplies go?", "the main doors jammed"),
    ("kite day", "string reels", "the canvas tote", "Where did we leave the line?", "the field was reseeded"),
    ("mending circle", "sewing kits", "the wicker basket", "Where are the needles and thread?", "the overhead lights flickered"),
    ("bird count", "field guides", "the glove compartment", "Where are the identification books?", "the north hide was closed"),
    ("coding meetup", "USB adapters", "the laptop sleeve", "Where are the dongles?", "the Wi-Fi was down"),
    ("drama reading", "scripts", "the prop trunk", "Where are the actors’ copies?", "the stage was being painted"),
    ("trail cleanup", "grabbers", "the shed rafters", "Where are the litter pickers?", "a tree fell across the entrance"),
    ("weaving lesson", "shuttles", "the linen chest", "Where are the weaving tools?", "the roof needed work"),
    ("kayak briefing", "route maps", "the orange dry bag", "Where did we stash the navigation sheets?", "the pontoon was unstable"),
    ("robotics lab", "servo motors", "the foam case", "Where are the actuators?", "the benches lost power"),
    ("puppet show", "hand puppets", "the costume rail bag", "Where are the characters stored?", "the curtain rail came loose"),
]
SIZES = (100, 500, 2000)


def project(index, rng):
    """In project number and seeded stream. Out five fictional notes and facts for one distinct event."""
    activity, item, place, query, reason = EVENTS[index % len(EVENTS)]
    name = f"{activity.title()} {rng.randrange(1000, 10000)}"
    if index >= len(EVENTS):
        place = rng.choice([e[2] for e in EVENTS if e[2] != place])
        reason = rng.choice([e[4] for e in EVENTS if e[4] != reason])
    old, new = rng.sample(["Atrium", "Cedar Hall", "East Annex", "Garden Room", "Depot", "Orchard"], 2)
    lead, backup = rng.sample("Nadia Farah Samir Lin Jo Hadi Noor May Ravi Omar Hana Alex".split(), 2)
    count, added = rng.randint(12, 48), rng.randint(3, 14)
    required = count + added + rng.choice([-5, -2, 2, 4])
    rate = rng.randint(2, 7)
    location = f"Moved to {new} because {reason}."
    stock = f"Opening balance | {count}"
    delivery = f"Received {added} more {item} in the last delivery. Nothing issued or lost since the opening count."
    target = f"We need {required} {item}"
    usage = f"We used {rate} {item} per session"
    preposition = "on" if place in {"the drying rack", "the shed rafters"} else "in"
    handover = f"I left the {item} {preposition} {place}."
    duty = f"{lead} will open up."
    price = f"{rng.randint(3, 55)} riyals"
    time = f"{rng.randint(8, 11)}:{rng.choice(['00', '15', '30'])} am"
    approver = rng.choice(["Mina", "Ben", "Dana", "Ali"])
    details = [
        (3, f"What was the unit price of the {item} in the last delivery?", price, f"Paid {price} per unit."),
        (1, "What time will the doors open?", time, f"Doors open at {time}."),
        (1, "Who approved the venue change?", approver, f"{approver} approved the move."),
        (1, "Who is responsible for opening up?", lead, duty),
    ]
    rng.shuffle(details)
    recorded = details[:1] if index < len(EVENTS) else details
    notes = [
        f"# {name} / draft\n\nPencil in {old}. {backup} can cover the welcome desk if needed.\n"
        f"{target} for the opening day. No borrowing from the other groups this time.\n",
        f"# Change of plan — {name}\n\nCross out {old} on the flyer. {location} "
        f"This is final. {backup} is on cleanup.\n",
        f"# {name}\n\n## Store ledger — {item}\n\n| Entry | Units |\n| --- | --- |\n"
        f"| {stock} |\n\nCounted before the last delivery. Excludes broken stock.\n",
        f"# {name} / voice memo\n\n{delivery} {handover} Please bring the empty cartons back.\n",
        f"# {name} — last season\n\n{usage} on average. "
        "Attendance varied a lot. Keep the sign-in sheets until the annual review.\n",
    ]
    for file_index, _, _, fact in recorded:
        notes[file_index] += fact + "\n"
    files = [f"{rng.getrandbits(64):016x}.md" for _ in notes]
    labels = dict(name=name, item=item, query=query, place=place, reason=reason, new=new, details=details,
                  total=count + added, required=required, rate=rate, files=files,
                  evidence=[(0, target), (1, location), (details[0][0], details[0][3]),
                            (2, stock), (3, delivery), (3, handover), (4, usage)])
    return dict(zip(files, notes, strict=True)), labels


def questions(index, data):
    """In project facts. Yield natural questions, answer targets and separately anchored premises."""
    name, item = data["name"], data["item"]
    total, required, rate = data["total"], data["required"], data["rate"]
    sessions = 3 + index % 5
    gap = total - required
    status = f"Yes, {gap} spare" if gap > 0 else f"No, short by {-gap}"
    known, *missing = data["details"]
    rows = [
        ("lookup", known[1], known[2], [2]),
        ("paraphrase", data["query"], data["place"], [5]),
        ("correction", "Where are we meeting after the change?", data["new"], [1]),
        ("synthesis", "Why did we relocate and where were the supplies left?", f"{data['reason']}. {data['place']}", [1, 5]),
        ("calculation", f"How many {item} do we have after the last delivery?", total, [3, 4]),
        ("inference", f"Do we have enough {item} for opening day? By how many?", status, [0, 3, 4]),
        ("projection", f"If last season’s average holds, how many {item} would we use over "
                       f"{sessions} sessions?", sessions * rate, [6]),
    ]
    rows.extend(("missing", detail[1], None, []) for detail in missing)
    random.Random(83 + index).shuffle(rows)
    for n, (kind, question, target, premises) in enumerate(rows):
        answers = []
        for p in premises:
            file_index, quote = data["evidence"][p]
            file = data["files"][file_index]
            answers.append(dict(text=quote, sources=[dict(file=file, quote=quote)]))
        yield dict(id=f"scale-{index:02}-{n}", kind=kind, question=f"{name}: {question}",
                   target=target, answers=answers, split="validation" if index % 5 == 4 else "dev")


def background(sources, rng):
    """In frozen articles. Out shuffled short and long documents with no shared paragraphs."""
    paragraphs, longer = set(), []
    for title, text in sources.items():
        if title in BOOKS:
            continue
        parts = [p.strip() for p in text.split("\n\n") if p.strip()]
        while len(longer) < 50 and len(parts) >= 5:
            longer.append("\n\n".join(parts[:5]))
            parts = parts[5:]
        paragraphs.update(parts)
    for text in longer:
        paragraphs.difference_update(text.split("\n\n"))
    if len(longer) != 50 or len(paragraphs) < 900:
        raise ValueError("Insufficient background documents")
    prose = longer + rng.sample(sorted(paragraphs), 900)
    rng.shuffle(prose)
    return prose


def build():
    """In pinned expanded sources. Out cumulative documents and fixed cases. Reject collisions or bad anchors."""
    sources, _ = dataset()
    rng = random.Random(73129)
    prose = background(sources, rng)
    docs, cases, names = {}, [], set()
    for index in range(210):
        notes, data = project(index, rng)
        if data["name"] in names:
            raise ValueError("Duplicate event")
        names.add(data["name"])
        docs.update(notes)
        if index < 20:
            cases.extend(questions(index, data))
        else:
            for _ in range(5):
                docs[f"{rng.getrandbits(64):016x}.md"] = prose.pop() + "\n"
    if len(docs) != SIZES[-1] or len(set(docs.values())) != len(docs):
        raise ValueError("Duplicate document")
    answer_key(cases, docs)
    return docs, cases


def save(root, docs, cases):
    """In fresh root and validated fixtures. Write nested snapshots, checksums and isolated labels."""
    root.mkdir(parents=True)
    for size in SIZES:
        vault = root / str(size) / "vault"
        vault.mkdir(parents=True)
        hashes = {}
        for file, text in list(docs.items())[:size]:
            raw = text.encode()
            (vault / file).write_bytes(raw)
            hashes[file] = hashlib.sha256(raw).hexdigest()
        (vault.parent / "manifest.json").write_text(json.dumps(hashes, indent=2), encoding="utf8")
    labels = "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)
    (root / "questions.jsonl").write_bytes(labels.encode())


def main():
    """In new output directory. Materialize deterministic benchmark files without running models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, *build())


if __name__ == "__main__":
    main()
