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
- [ ] `neuralese stage0 check --model qwen --format float32 --device cuda` fails on an RTX PRO 4000 Blackwell
  ("batched prediction differs from single-prompt prediction"): the largest last-token logit difference between the
  batched and single-prompt runs was 3.2e-5, above the float32 tolerance in `model._agree`
  (`src/neuralese/thoughts/model.py:269`, rtol 1e-4, atol 1e-5); the top token agreed on all three check prompts and
  TF32 was off (`docs/measurements/2026-12-stage3.md`, "Machine facts"). Decide whether the float32 tolerance should
  be looser on a GPU, or the check should compare top tokens there, before the next GPU run that relies on
  `stage0 check`.
- [ ] Owner decision: whether to do more with the thoughts half after stage 3 closed negative
  (`docs/measurements/2026-12-stage3.md`). Not tested there: the fitted correction, trained detectors, Pythia-410m or
  other models, other positions. Any such work is a new experiment; 20 of the 76 development pairs were already seen
  by the review peer (18 with model outputs, 2 as text) and must be left out or disclosed
  (`docs/measurements/stage3-pilot/earlier-cpu-checks/seen-out.txt`, `seen-text-out.txt`).
- [ ] Owner decision: whether to run a stage 2 v2. The test result (`docs/measurements/2026-12-stage2.md`, "Test
  result") shows the translator is not better than the direct baseline. A v2, for example matching with several
  half-A listeners, would be a new experiment with its own development choices.
