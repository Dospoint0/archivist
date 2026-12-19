"""Compare staged, evidence-only reader and reviewer routes.

Index: routes, decisions, outcomes, summarize, main.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.benchmark_notes import dataset
from scripts.freeze_scaled_search import fixture
from scripts.reader_replay import COMPLEX
from scripts.retrieval_scores import answer_key
from scripts.review_candidates import candidates, trials
from scripts.score_placement import hits


def routes(readers, advised, checks):
    """In reader IDs, wider Qwen selections and binary checks. Yield selected ID or zero and ordered calls."""
    tiny, primary, mini = readers["tiny"], readers["deberta"], readers["mini"]
    both = tiny and primary
    agree = both and tiny == primary

    def run(mode, judge):
        """In a fixed policy and reviewer. Record only needed calls, checking any replacement at most once."""
        calls = []

        def accept(model, number):
            """In a positive candidate. Track one binary call and return its recorded choice."""
            calls.append((model, number))
            return checks[model][number]

        def wide(reader="tiny"):
            """In current line. Track full-context Qwen review using one reader hint."""
            calls.append(("qwen", 0 if reader == "tiny" else -1))
            return advised[reader] or []

        if mode == "solo":
            return (primary if primary and accept(judge, primary) else 0), calls
        if mode in ("screen", "screen_retry"):
            if both and accept(judge, primary):
                return primary, calls
            if mode == "screen_retry" and both and not agree and accept(judge, tiny):
                return tiny, calls
            return 0, calls
        if mode == "rescue":
            candidate = primary or tiny
            if not candidate or agree:
                return candidate, calls
            return (candidate if accept(judge, candidate) else 0), calls
        if mode == "checked_rescue" and not both and (tiny or primary):
            candidate = tiny or primary
            other = "tiny" if primary else "deberta"
            return (candidate if candidate in wide(other) and accept(judge, candidate) else 0), calls
        if mode in ("all_check", "narrow_first", "break_tie", "checked_rescue", "agreement_check") and agree:
            return (primary if accept(judge, primary) else 0), calls
        if mode == "wide_rescue" and not both and (tiny or primary):
            candidate = tiny or primary
            # Ask with the other reader's decline as a counterweight.
            return (candidate if candidate in wide("tiny" if primary else "deberta") else 0), calls
        if not both or agree:
            return both, calls
        if mode in ("narrow_first", "break_tie"):
            supported = [n for n in (primary, tiny) if accept(judge, n)]
            if mode == "break_tie" and len(supported) == 1:
                return supported[0], calls
            if not supported:
                return 0, calls
            shortlist = wide()
            return next((n for n in supported if n in shortlist), 0), calls
        if mode == "majority" and mini in (tiny, primary):
            return mini, calls
        if mode == "wide_first":
            shortlist = wide()
            order = dict.fromkeys([primary, tiny, *shortlist])
            for number in order:
                if number in shortlist and accept(judge, number):
                    return number, calls
            return 0, calls
        if mode in ("wide_vote", "wide_rescue", "wide_alternate", "repeat", "all_check", "verify_vote",
                    "checked_rescue", "agreement_check"):
            shortlist = wide("deberta" if mode == "wide_alternate" else "tiny")
            number = next((n for n in (primary, tiny) if n in shortlist), 0)
            if number and mode == "repeat" and number not in wide("deberta"):
                return 0, calls
            if number and mode in ("verify_vote", "all_check", "checked_rescue") and not accept(judge, number):
                return 0, calls
            return number, calls
        if accept(judge, primary):
            if mode == "confirm" and not accept("qwen", primary):
                return 0, calls
            return primary, calls
        if mode == "challenge" and accept("qwen", primary):
            return primary, calls
        if mode == "retry" and accept(judge, tiny):
            return tiny, calls
        if mode == "replace":
            for number in wide():
                if number != primary and accept(judge, number):
                    return number, calls
        return 0, calls

    for mode in ("wide_vote", "wide_rescue", "wide_alternate", "repeat"):
        yield mode, *run(mode, "qwen")
    for judge in checks:
        for mode in ("solo", "screen", "screen_retry", "break_tie", "tie", "rescue", "majority", "retry", "wide_first", "replace",
                     "verify_vote", "all_check", "narrow_first", "agreement_check", "checked_rescue"):
            yield f"{judge}_{mode}", *run(mode, judge)
        if judge != "qwen" and "qwen" in checks:
            for mode in ("confirm", "challenge"):
                yield f"{judge}_{mode}", *run(mode, judge)


def decisions(directory, model):
    """In named model. Reject duplicate checks when joining previously saved and new decisions."""
    sources = [directory / f"review-{model}.jsonl"]
    if model == "jev":
        sources.append(directory / "decisions.jsonl")
    data = defaultdict(dict)
    for path in sources:
        with path.open() as stream:
            for row in map(json.loads, stream):
                *key, number = row["key"]
                checks = data[tuple(key)]
                if number in checks:
                    raise ValueError(f"Repeated decision {key}")
                checks[number] = row["margin"] > 0
    return data


def outcomes(directory, root, models):
    """In paired traces. Join labels only after selection, requiring the correct file and complete span."""
    docs, cases = fixture(root, 100)
    gold = answer_key(cases, docs)
    labels = {c["id"]: c for c in cases}
    _, _, original = dataset()
    reviewers = {m: decisions(directory, m) for m in models}
    offsets = Counter()
    for key, rows, readers, advised in trials(directory):
        trial, ident, question = key
        checks = {m: data[key] for m, data in reviewers.items()}
        expected = set(candidates(readers, advised))
        if any(set(scores) - {0} != expected for scores in checks.values()):
            raise ValueError(f"Missing or unmatched candidate checks for {key}")
        choices = list(routes(readers, advised, checks))
        if trial == 1:
            facts = original[ident][offsets[ident]:offsets[ident]+1]
            offsets[ident] += 1
            label = dict(kind="original", split="original")
        else:
            facts = gold[ident]
            label = labels[ident]
        category = "direct" if facts else "missing"
        if label["kind"] in COMPLEX:
            category = "supported" if hits(facts, rows) == len(facts) else "incomplete"
        for method, number, calls in choices:
            invalid = any(n <= 0 and advised["tiny" if n == 0 else "deberta"] is None for _, n in calls)
            if category == "direct":
                ok = bool(number and hits(facts, [rows[number-1]]))
            elif category == "missing":
                ok = number == 0 and not invalid
            else:
                ok = bool(number)
            yield dict(trial=trial, key=ident, question=question, split=label["split"], method=method,
                       category=category, number=number, calls=calls,
                       invalid=invalid, ok=ok)
    if len(offsets) != len(original) or any(offsets[k] != max(1, len(f)) for k, f in original.items()):
        raise ValueError("Incomplete original case replay")


def summarize(records):
    """In per-line outcomes. Count paired questions once, and count within-question GPU transitions."""
    cases = defaultdict(list)
    for row in records:
        cases[row["trial"], row["method"], row["category"], row["key"]].append(row)
    counts = defaultdict(Counter)
    for (trial, method, category, _), lines in cases.items():
        group = counts[trial, method]
        group[category] += all(r["ok"] for r in lines)
        if category in ("direct", "missing"):
            sequence = [model for r in lines for model, _ in r["calls"]]
            group["calls"] += len(sequence)
            group["switches"] += sum(a != b for a, b in zip(sequence, sequence[1:]))
            group["dual"] += len(set(sequence)) > 1
    return counts


def main():
    """In completed replays and new trace path. Write routing decisions and print per-vault comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path("tests/tmp/scale-v1"))
    parser.add_argument("--models", nargs="+", choices=("jev", "qwen", "intern"), default=["jev", "qwen", "intern"])
    args = parser.parse_args()
    records = list(outcomes(args.directory, args.root, args.models))
    with args.output.open("x") as out:
        for row in records:
            print(json.dumps(row), file=out)
    for key, counts in summarize(records).items():
        print(*key, dict(counts))


if __name__ == "__main__":
    main()
