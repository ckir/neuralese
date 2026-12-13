# Open items

Tracked work that is not part of a plan yet. Add an item as `- [ ] <fact>`, with what is known; remove it in the
commit that resolves it.

- [ ] The development virtual environment lost installed package code twice on 2026-12-13: numpy (during
  capstone round 1 of the toolchain branch), then anyio, hf_xet, iniconfig, kernels, linkify_it and ty (found
  when `just check` failed to import iniconfig). Each time the `*.dist-info` metadata stayed and the package
  directory was gone. Repaired with `uv sync --locked --inexact --reinstall-package <name>`; linkify-it-py (not
  in the default sync set, unused) is still broken. Cause unknown. Leading hypothesis, unproven: a sync from
  another checkout or environment uninstalled an older copy of each package, whose RECORD listed the same file
  paths. To detect it, list RECORD entries that are missing on disk:
  `cd .venv/lib/python3.*/site-packages && python3 -c "import csv,glob,os; print([r for f in glob.glob('*.dist-info/RECORD') for r,*_ in csv.reader(open(f)) if not r.startswith('..') and '__pycache__' not in r and not os.path.exists(r)])"`.
  If it happens again, record the time and every command run against `.venv` in the minutes before it.
- [ ] Two tests have never run anywhere: `test_unrelated_with_a_cuda_generator` and
  `test_a_cuda_generator_with_vectors_on_the_cpu_gives_a_cpu_result` (`tests/test_controls.py:76` and `:138`). Both
  skip without a CUDA device, and no CI runner has one (`ci.yml` uses ubuntu-latest; `platforms.yml` uses
  windows-latest and macos-latest). They cover a CPU generator meeting CUDA vectors in `scoring/controls.py`, and the
  reverse (test audit item B-G17). Run `uv run pytest tests/test_controls.py -k cuda` once on a GPU machine, for
  example the next rented box.
- [ ] Stage 3 (thoughts, fixed sentences; spec `docs/superpowers/specs/2026-12-10-neuralese-translator-design.md`,
  section "Stage 3") has no plan yet. Two inputs are already recorded: its run size was worked out from CPU timings
  and needs measuring again on a GPU (`docs/measurements/2026-12-stage0-gpu.md`, last section); and the 20 training
  and development survivors whose answer is written in their own step-2 prompt are reported separately, as a
  diagnostic and not a filter (same file, owner ruling 2026-12-12).
- [ ] Owner decision: whether to run a stage 2 v2. The test result (`docs/measurements/2026-12-stage2.md`, "Test
  result") shows the translator is not better than the direct baseline. A v2, for example matching with several
  half-A listeners, would be a new experiment with its own development choices.
