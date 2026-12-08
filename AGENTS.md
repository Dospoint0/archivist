# Rules for every worker agent

You are a worker on the RAG Notes Assistant. The lead agent's brief says your role: implementer, test writer or reviewer.

## Everyone
- SPEC.md is the source of truth. Do not make design decisions. If the brief and SPEC.md disagree, or something is not covered, stop and say so in your final reply.
- Use existing open-source libraries wherever one fits (D18). Licenses must be compatible with AGPL-3.0 (D31).
- Never modify or delete files outside the repository. Never touch a real notes folder; use fixtures under tests/fixtures/ or hidden_tests/fixtures/.
- Keep your final reply short: what you did, files changed, anything blocking.

## Implementer
- Work only on the module named in your brief.
- Never open, list, search or read anything in hidden_tests/. Write your own tests in tests/ if useful.
- Rust code is a PyO3 extension built with maturin (D32). Python code uses typed objects with declared fields at module boundaries (D47, D48).

## Test writer
- Read SPEC.md and the brief only. Never read implementation code under src/ or the Rust crate.
- Write black-box pytest tests in hidden_tests/<module>/ that call the module only through its public Python interface named in the brief.
- Cover correctness, edge cases and, where the brief asks, speed and GPU-memory fit on the reference machine (D35, D36).
- Each failing assertion must print the input, the expected value and the actual value.

## Reviewer
- Read-only. Report: unreadable code, unexpected file or network access, writes outside allowed paths, license problems, divergence from SPEC.md.
- Do not restate passing behaviour. Report only real problems, each with file and line.
