"""Offline paired scoring of the 2B decision replay against its source run.

Run python -m scripts.score_decision SOURCE_RUN REPLAY_RUN. Both databases open read-only.
Index: traces, trial, compare, report, main.
"""
import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from statistics import median

from scripts import benchmark_decision as decision
from scripts import benchmark_evidence as study
from scripts import benchmark_gguf as bench
from scripts.retrieval_scores import answer_key, measure
from scripts.retrieval_variants import span

BASELINE = "qwen35-2b"


def traces(directory, config):
    """In run path and config. Out completed options traces by (pass, question), read-only.

    Raises if any planned trial of that config is missing, so partial runs are never compared.
    """
    uri = (directory / "results.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = db.execute("SELECT pass, question_id, outcome, trace FROM work "
                          "WHERE config=? AND method='options'", (config,)).fetchall()
    if not rows or any(outcome is None for *_, outcome, _ in rows):
        raise ValueError(f"incomplete {config} options trials in {directory.name}")
    return {(p, qid): json.loads(trace) for p, qid, _, trace in rows}


def trial(trace, facts, sources):
    """In one trace and required facts. Out outcome, support and cost for offline comparison.

    Unanswerable questions have no facts; they succeed only by abstaining.
    """
    rows = [span(q) for q in trace["quotes"]] if trace["outcome"] == "answer" else []
    metrics = measure(rows, facts, sources)
    if facts:
        success = trace["outcome"] == "answer" and metrics["text_hits"] == len(facts)
    else:
        success = trace["outcome"] == "abstain"
    return dict(outcome=trace["outcome"], success=success, answerable=bool(facts),
                text_hits=metrics["text_hits"], facts=len(facts), items=metrics["items"],
                bytes=metrics["bytes"], coverage=metrics["coverage"],
                selection_ns=trace["selection_ns"])


def compare(source, replay, keys, sources, corpora):
    """In matched trace maps. Out per-trial pairs, rejecting differing questions or pools."""
    if source.keys() != replay.keys():
        raise ValueError("source and replay trials differ")
    pairs = []
    for key in sorted(source):
        old, new = source[key], replay[key]
        if old["question"] != new["question"] or old["pool"] != new["pool"]:
            raise ValueError(f"unmatched evidence for {key}")
        qid, data = key[1], sources[corpora[key[1]]]
        pairs.append(dict(pass_=key[0], question_id=qid, corpus=corpora[qid],
                          before=trial(old, keys[qid], data), after=trial(new, keys[qid], data)))
    return pairs


def report(pairs):
    """In pairs. Out grouped counts with denominators, paired gains and losses and median selection time."""
    out = {}
    for label, test in (("answerable", lambda p: p["before"]["answerable"]),
                        ("unanswerable", lambda p: not p["before"]["answerable"])):
        group = [p for p in pairs if test(p)]
        entry: dict = dict(trials=len(group))
        for side in ("before", "after"):
            trials = [p[side] for p in group]
            entry[side] = dict(Counter(t["outcome"] for t in trials),
                               success=sum(t["success"] for t in trials),
                               fact_hits=sum(t["text_hits"] for t in trials),
                               facts=sum(t["facts"] for t in trials),
                               bytes=sum(t["bytes"] for t in trials),
                               median_selection_ms=round(median(t["selection_ns"] for t in trials) / 1e6)
                               if trials else None)
        entry["gained"] = sum(not p["before"]["success"] and p["after"]["success"] for p in group)
        entry["lost"] = sum(p["before"]["success"] and not p["after"]["success"] for p in group)
        out[label] = entry
    return out


def main(argv=None):
    """In source and replay run IDs. Print grouped JSON and write per-trial pairs next to the replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("replay")
    args = parser.parse_args(argv)
    sets = study.fixtures(False)
    keys, sources, corpora = {}, {}, {}
    for name, data in sets.items():
        root = study.CHALLENGE if name == "babbage" else bench.FIXTURE
        keys.update(answer_key(map(json.loads, (root / "questions.jsonl").read_bytes().splitlines()),
                               data.sources))
        sources[name] = data.sources
        corpora.update(dict.fromkeys(data.questions, name))
    replay_dir = study.run_path(args.replay)
    if json.loads((replay_dir / "manifest.json").read_bytes()).get("source") != args.source:
        raise ValueError("replay was not made from this source run")
    pairs = compare(traces(study.run_path(args.source), BASELINE),
                    traces(replay_dir, decision.CONFIG), keys, sources, corpora)
    with (replay_dir / "paired.jsonl").open("w", encoding="utf-8") as out:
        for row in pairs:
            print(json.dumps(row), file=out)
    print(json.dumps({corpus: report([p for p in pairs if p["corpus"] == corpus])
                      for corpus in sets} | {"all": report(pairs)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
