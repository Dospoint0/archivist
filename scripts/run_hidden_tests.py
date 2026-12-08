#!/usr/bin/env python3
"""Run hidden tests and print a short summary for the lead agent.

Usage:
    python scripts/run_hidden_tests.py            # all modules
    python scripts/run_hidden_tests.py search     # one module (hidden_tests/search)

Prints only: counts, and for each failure its test id and a trimmed message.
Exit code: 0 if all passed, 1 otherwise.
"""
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HIDDEN = ROOT / "hidden_tests"
MAX_MSG = 600  # characters per failure message


def main() -> int:
    target = HIDDEN / sys.argv[1] if len(sys.argv) > 1 else HIDDEN
    if not target.exists():
        print(f"No tests found at {target.relative_to(ROOT)}")
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.xml"
        subprocess.run(
            [sys.executable, "-m", "pytest", str(target), "-q", "-p", "no:cacheprovider",
             f"--junitxml={report}"],
            cwd=ROOT, capture_output=True, text=True,
        )
        if not report.exists():
            print("pytest did not produce a report (collection or import error).")
            return 1
        tree = ET.parse(report)

    total = passed = 0
    failures = []
    for case in tree.iter("testcase"):
        total += 1
        problem = case.find("failure")
        if problem is None:
            problem = case.find("error")
        if case.find("skipped") is not None:
            continue
        if problem is None:
            passed += 1
            continue
        test_id = f"{case.get('classname', '')}::{case.get('name', '')}"
        text = (problem.get("message") or "") + "\n" + (problem.text or "")
        text = text.strip()
        if len(text) > MAX_MSG:
            text = text[:MAX_MSG] + " ...[trimmed]"
        failures.append((test_id, text))

    skipped = total - passed - len(failures)
    print(f"{passed}/{total} passed, {len(failures)} failed, {skipped} skipped")
    for test_id, text in failures:
        print(f"\nFAIL {test_id}\n{text}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
