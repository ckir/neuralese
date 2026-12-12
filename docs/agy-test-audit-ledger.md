# agy test-audit ledger

One row per completed test-coverage audit (does the suite catch the next regression?). The range's right end
is the last commit the audit covered: the last gap-closing commit if it closed any. Newest row at the bottom.
Escape every `|` inside a cell as `\|`. This is a record, not a proof.

| Date | Range | Rounds | Verdict | Evidence | Discarded below the floor (anti-sweep) |
|---|---|---|---|---|---|
| 2026-12-12 | `0477521..7c42b06` (code reviewed at 9538cf5; `src/` unchanged since) | 2 audit consults (part A: thoughts/*, stage0, cli; part B: scoring, records, provenance, fetch, pins) + 1 design consult for the replay test | GAPS FOUND, every gap disposed: 34 FOLDED (19 high, 15 medium); REJECTED 4 (G9 count site and the B7 seed-dominance half are already caught; B-G10 and D8 are equivalent mutants); DISCARDED-BELOW-FLOOR 2 (A-G8, the final-test refusal race); DEFERRED-TO-ANOMALIES 5 (A-G11, A-G12, A-G16, D9 owner-deferred; B-G17 CUDA-only, unverified); replay test added at the owner's request | Fold commit 7c42b06 (53 new test cases + tests/test_replay.py, 5 tests); briefs `.clavity/seams/neuralese-a-test-audit.md`, `neuralese-b-test-audit.md`, `neuralese-replay-first.md`; every gap checked by a logic mutant against the full suite and every new test proven to fail under its mutants (56 of 56 caught); a mutmut 3.10 run (3392 mutants) supplied 9 more candidate gaps agy did not raise (D1-D9: 7 closed, D8 rejected, D9 deferred) | A-G8: `add_special_tokens=False` in `first_tokens` cannot matter for the two pinned tokenizers (measured: neither adds a token); the stage 0 final-test refusal race only changes the error message, the marker is still opened with mode `"x"` |
