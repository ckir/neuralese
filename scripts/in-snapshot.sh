#!/usr/bin/env bash
# Run a command inside a temporary copy of the staged index, so the pre-commit hook checks exactly what is
# being committed, whatever else is on disk (unstaged edits, a partial `git add -p`, untracked files).
# Usage: in-snapshot.sh <command...>
#
# During `git commit -a` or `git commit <path>` git points GIT_INDEX_FILE at the index it is committing, and
# checkout-index reads that one. The copy is a git repository of its own (no commits), so ruff applies
# .gitignore there as it does here. The command runs with the copy as its working directory and the project's
# virtual environment (UV_PROJECT_ENVIRONMENT, else .venv) first on PATH; it is never synced from here.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
venv=${UV_PROJECT_ENVIRONMENT:-$repo/.venv}
case "$venv" in /*) ;; *) venv=$repo/$venv ;; esac # uv reads a relative value from the project root
if [ ! -x "$venv/bin/ruff" ]; then
    echo "in-snapshot.sh: no ruff in $venv; run \`just setup\` (installs the dev tools and these hooks)" >&2
    exit 1
fi
parent=${TMPDIR:-/tmp}

# Each copy is removed on exit. One left behind by a hard kill (lefthook kills its jobs with SIGKILL when
# interrupted without a terminal) is removed by a later run once it is an hour old. The trailing slash makes
# find enter $parent when it is a symlink (macOS /tmp).
find "$parent/" -maxdepth 1 -name 'neuralese-snapshot.*' -mmin +60 -exec rm -rf {} + 2>/dev/null || true
snapshot=$(mktemp -d "$parent/neuralese-snapshot.XXXXXX")
trap 'rm -rf "$snapshot"' EXIT

git checkout-index --all --prefix="$snapshot/"
# Without git's hook variables, which would point git init at this repository instead of the copy.
env -u GIT_DIR -u GIT_WORK_TREE -u GIT_INDEX_FILE -u GIT_OBJECT_DIRECTORY git init --quiet "$snapshot"
export PATH="$venv/bin:$PATH"
cd "$snapshot"
"$@"
