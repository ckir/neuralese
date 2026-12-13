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
