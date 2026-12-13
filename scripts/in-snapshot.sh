#!/usr/bin/env bash
# Run a command inside a temporary copy of the staged index, so the pre-commit hook checks exactly what is
# being committed, whatever else is on disk (unstaged edits, a partial `git add -p`, untracked files).
# Usage: in-snapshot.sh <command...>
#
# During `git commit -a` or `git commit <path>` git points GIT_INDEX_FILE at the index it is committing, and
# checkout-index reads that one. The copy is a git repository of its own (no commits), so ruff applies
# .gitignore there as it does here. The command runs with the copy as its working directory and the project's
# virtual environment first on PATH: UV_PROJECT_ENVIRONMENT, else this checkout's .venv, else the main
# checkout's .venv (a linked worktree, such as one under .claude/worktrees/, shares the hook but usually has
# no .venv of its own). The environment is never synced from here, and the command runs without git's hook
# variables (GIT_DIR, GIT_INDEX_FILE, ...), so nothing it runs can act on this repository.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
main=$(cd "$(git rev-parse --git-common-dir)/.." && pwd -P)
if [ -n "${UV_PROJECT_ENVIRONMENT:-}" ]; then
    venv=$UV_PROJECT_ENVIRONMENT
    case "$venv" in /*) ;; *) venv=$repo/$venv ;; esac # uv reads a relative value from the project root
elif [ -d "$repo/.venv" ]; then
    venv=$repo/.venv
else
    venv=$main/.venv
fi
tool=$1
if [ "$tool" = uv ]; then
    command -v uv >/dev/null || { echo "in-snapshot.sh: uv is not on PATH (see .claude/recommended-tools.json)" >&2; exit 1; }
elif [ ! -x "$venv/bin/$tool" ]; then
    echo "in-snapshot.sh: no $tool in $venv; run \`just setup\` (installs the dev tools and the hook)" >&2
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
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_COMMON_DIR GIT_PREFIX
git init --quiet "$snapshot"
export PATH="$venv/bin:$PATH"
cd "$snapshot"
"$@"
