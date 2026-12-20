"""Reproduce reviewed complex-v1 totals from local outputs, without publishing prose."""
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

from scripts.score_reader_replay import checked_gate

# Zero-based rows in the exact reviewed export. Labels describe the answer itself.
# An unsupported lucky guess never earns grounded credit.
EXPORT = "743fc6aa4d700e67ed8ea8f0d84eba630d428cfb246cae1faf6111367c41408a"
CALCULATIONS = {
    3, 9, 15, 25, 34, 40, 51, 54, 65, 69, 74, 80, 89, 95, 102, 109, 117,
    129, 139, 142, 146, 147, 161, 165, 171, 178, 183, 189, 197, 208, 222,
    229, 231, 249, 259, 267, 276, 281, 285, 303, 309, 317, 328,
}
# 57 explains the right surplus despite an additional receipt amount.
# 264 gives the right shortfall but contradicts it in the explanation.
INFERENCES = {26, 27, 46, 57, 130, 154, 288}


def reviewed(data):
    """Bind manual labels to the frozen input including its row order."""
    if hashlib.sha256(data).hexdigest() != EXPORT:
        raise ValueError("Different complex answer export, review it before scoring")
    for i, line in enumerate(data.splitlines()):
        row = json.loads(line)
        row["match"] = dict(calculation=i in CALCULATIONS, inference=i in INFERENCES,
                            synthesis=True, projection=i != 5)[row["kind"]]
        yield row


def report(directory):
    """Join natural decisions by question and size. Controls never receive gate credit."""
    rows = list(reviewed((directory / "complex-v1.jsonl").read_bytes()))
    intern = checked_gate(directory, "intern_all_check")
    groups = defaultdict(list)
    pairs = {}
    for r in rows:
        key = r["trial"], r["key"], r["question"]
        number, invalid = intern[key]
        if not 0 <= number <= len(r["rows"]):
            raise ValueError("Invalid Intern passage")
        r["intern"] = bool(number) and not invalid
        r["cited"] = r["match"] and r["retrieved"] and r["citations"]["correct"]
        arm = "control" if r["supplemented"] else "natural"
        for sub in ("all", r["kind"], r["trial"], r["split"], (r["trial"], r["split"], r["kind"])):
            groups[arm, sub].append(r)
        if arm == "natural":
            pairs[key] = r
    print("arm group N retrieved target invalid coverage exclusive grounded+cited",
          "Qwen(admit-complete admit-missing grounded+cited) Intern(same)")
    for (arm, sub), batch in groups.items():
        counts = [len(batch), sum(r["retrieved"] for r in batch), sum(r["match"] for r in batch),
                  sum(r["finish"] != "stop" for r in batch),
                  sum(r["citations"]["found"] == r["citations"]["required"] for r in batch),
                  sum(r["citations"]["correct"] for r in batch), sum(r["cited"] for r in batch)]
        if arm == "natural":
            for gate in ("passed", "intern"):
                selected = [r for r in batch if r[gate]]
                complete = sum(r["retrieved"] for r in selected)
                counts.extend([complete, len(selected) - complete, sum(r["cited"] for r in selected)])
        print(arm, sub, *counts)
    paired = [(pairs[r["trial"], r["key"], r["question"]], r) for r in groups["control", "all"]]
    for field in ("match", "cited", "intern"):
        comparisons = ([(r["passed"], r["intern"]) for r in pairs.values() if r["cited"]]
                       if field == "intern" else [(a[field], b[field]) for a, b in paired])
        print(field, "gains", sum(b and not a for a, b in comparisons),
              "losses", sum(a and not b for a, b in comparisons))
    times = [r["seconds"] for r in rows[1:]]
    print("warm median, p95", statistics.median(times), statistics.quantiles(times, n=100)[94])


if __name__ == "__main__":
    report(Path("tests/tmp/readers"))
