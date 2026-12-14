# AGENTS.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

**Deprecated 2026-12-15 (owner ruling): superseded by https://github.com/ckir/neuralese-ng. This repository is
kept as the record of a closed proof of concept; do not start new work here.**

A translator for "neuralese" (vectors AI models use internally or send to each other) into English, where every
translation is scored against ground truth that does not come from the translator, beside trivial baselines and a
meaningless-vector control. The design, with every owner ruling, is
`docs/superpowers/specs/2026-12-10-neuralese-translator-design.md`; read its "Anti-goals" and "Owner rulings"
sections before changing scoring or training behaviour. Open work is in `TODO.md`.

Stages: 0 (environment gate and measurements, `neuralese stage0 ...`) and 1 (scoring core) are built; 2 (messages,
`neuralese messages ...`) is built and its once-only final test result is recorded in
`docs/measurements/2026-12-stage2.md`: the translator is **not** better than the direct baseline. That is the
reported result; the owner ruled on 2026-12-14 that there is no v2, so do not tune stage 2 to "fix" it.
Stage 3 (thoughts, fixed sentences) is closed as a negative result: a training-only pilot on Qwen2.5-1.5B found no
passing readout, layer and swap method (`docs/measurements/2026-12-stage3.md`, owner ruling 2026-12-14); stage 4 was
not run, and the owner ruled on 2026-12-14 that there is no further thoughts-half work. The locked environment installs CPU torch (PyTorch CPU index,
`pyproject.toml`) and the messages half runs on the CPU; the stage 0 commands accept `--device cuda` and were also
run on a rented GPU box (`docs/measurements/stage0-gpu/`).

## Commands

All go through `uv` with the lock file; `just` wraps them (`just` lists the recipes).

```
just setup                      # uv sync --locked, install the lefthook pre-commit hook, blame ignore-revs
just check                      # every gate CI runs, in order: lock, lint, types, secrets, test
just fmt                        # ruff format + ruff check --fix
just test                       # pytest -q -n auto --dist loadfile (one file per xdist worker)
just test tests/test_compare.py -k beats      # extra args pass through to pytest
uv run --locked pytest -q tests/test_cli.py::test_name   # a single test, without xdist
just verify-gates               # proves each gate blocks a planted violation, in a throwaway clone (Linux, network, minutes)
```

- Types: `ty check` over `src/` only (`[tool.ty.src]`). Lint: ruff, line length 120 (E501 ceiling 140).
- `just secrets` requires gitleaks 8.30.1 exactly (the version CI pins); tool versions are in
  `.claude/recommended-tools.json`.
- Use `--locked` everywhere. A `pyproject.toml` change needs a deliberate `uv lock`; never let a command rewrite
  `uv.lock` silently.
- The pre-commit hook (`lefthook.yml`) runs ruff and the lock check inside a snapshot of the staged index
  (`scripts/in-snapshot.sh`, ruff from `.venv`, uv from `PATH`; it never syncs), and gitleaks (on `PATH`) on the staged
  changes directly. Types and tests are not in the hook.
- CI: `ci.yml` (gates + tests on Python 3.12 and 3.14, Linux) is the required check. `platforms.yml` runs
  `scripts/platform-proof.sh` (hook + `just check`) on Windows (Git Bash) and macOS; code must stay portable to both.
- Two CUDA-only tests in `tests/test_controls.py` skip without a CUDA device, so they skip in CI; they passed on the
  rented GPU boxes (`docs/measurements/stage3-pilot/box-setup.log`).

## Architecture

`src/neuralese/`, entry point `cli.py` (`neuralese = neuralese.cli:main`). `cli.py` must not import torch while
parsing arguments; the subcommand modules are imported lazily.

- **Shared core**
  - `scoring/`: the rule every result is judged by. `compare.py` (a translator "beats" another score only if its
    margin exceeds the larger of the seed figure and the 95% paired-resampling item interval), `controls.py`
    (random-direction and unrelated-input vectors), `record.py` (the score record; a translator score is never
    printed without its baselines and control; `write_final` is the one place a final/test score is written, once),
    `splits.py` (deterministic train/development/test split by group hash).
  - `records.py`: every stored part (listener, agent, translator table) has a `.record.json` of what made it
    (part type, role, split, seed, format, code version, input checksums). Loading checks it and stops with what to
    run; a code-version-only mismatch loads with a warning.
  - `fetch.py` + `pins.py`: every download is pinned to a revision and SHA-256 and cached under `$NEURALESE_CACHE`
    (default `~/.cache/neuralese`). Data (corpus, TwoHopFact) is never committed.
  - `provenance.py`: checksums, code and library versions recorded with every result.
- **Messages half (stage 2)**, `messages/`: two agents (`agents.py`) learn to describe colours through a
  16-number vector; two human listeners (`listener.py`) are trained on the Colors in Context corpus
  (`corpus.py`), half A (the translator's listener, makes every development choice) and half B (the scoring
  listener, chooses nothing). `translate.py` belief-matches an agent message against human descriptions with
  decline cut-offs (prints `nothing readable`); `baselines.py`, `items.py` (item rules shared by calibration and
  scoring), `score.py` and `gates.py` (the yardstick and agent stop gates). `commands.py` is the CLI layer: step
  order listeners → agents → translator, each behind a gate, stored under `artifacts/messages/` (`--artifacts
  DIR`; not committed). `REQUIRES` / `_refusal` refuse a step whose upstream gates (`gates.json`) have not
  passed; before a step writes, `_invalidate` drops its own gate, `scores/development/` and (for listeners or
  agents) the translator files, and never touches `scores/final/`. Every fixed value lives in the frozen
  `settings.Settings`; tests pass a smaller instance (`tests/messages_corpus.py::tiny_settings`). Compute runs
  under `contexts.torch_threads(settings.compute_threads)` so results are reproducible.
- **Thoughts half (stages 0, 3, 4)**, `thoughts/` + `stage0.py`: loading pinned open models (Qwen2.5-1.5B,
  Pythia-410m), capturing/replacing hidden vectors (`model.py`; layer 0 = embeddings, layer k = output of block k),
  two-hop questions from TwoHopFact (split by middle fact; test questions only when asked for by name), worked
  examples, filters and pairing (filter questions, then pair, then filter pairs). `stage0.py` commands log phases
  to a flushed JSON-lines file beside `--out`.

## Rules the code and tests enforce

- Test splits are scored once: `messages score --final` refuses when `artifacts/messages/scores/final/` exists
  (`FinalExistsError`), and `stage0 count --final-test` refuses when its marker (created with mode `"x"`) exists.
  Do not delete these to "retry" a result; a failed pass is a reported result, not something to tune.
- Every choice (thresholds, k, T, cut-offs) is made on development data with the half-A listener; the scoring
  listener and test data must never feed back into the translator.
- Tests build tiny random Qwen2/GPTNeoX models and a synthetic corpus offline (`tests/conftest.py`); no test
  downloads. Tests that need the cache set `NEURALESE_CACHE` to a tmp path.
- Behaviours deliberately left untested are listed, with their compensation, in `docs/accepted-boundaries.md`;
  re-check the compensation if you touch an anchor listed there.
- `docs/measurements/` holds recorded runs. The result files, the stage 0 probe scripts
  (`docs/measurements/stage0/probes`) and the stage 3 pilot (`docs/measurements/stage3-pilot`), both excluded from
  ruff, are kept exactly as run; do not reformat or "fix" them.
  `docs/measurements/stage2/diagnose.py` is maintained code: linted and tested by
  `tests/test_messages_diagnose.py`.
- Review history is recorded in `docs/agy-capstone-ledger.md` and `docs/agy-test-audit-ledger.md`, one row per
  completed review.
