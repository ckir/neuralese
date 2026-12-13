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
# no .venv of its own). Before ruff runs, uv checks (without changing anything) that the environment holds
# exactly the dev tools the STAGED uv.lock pins, so the hook never reports what a different ruff than CI's
# would say. The environment is never synced from here, and the command runs without git's hook variables
# (GIT_DIR, GIT_INDEX_FILE, ...), so nothing it runs can act on this repository.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
main=$(cd "$(git rev-parse --git-common-dir)/.." && pwd -P)
if [ -n "${UV_PROJECT_ENVIRONMENT:-}" ]; then
    venv=$UV_PROJECT_ENVIRONMENT
    case "$venv" in /* | [A-Za-z]:[\\/]*) ;; *) venv=$repo/$venv ;; esac # uv reads a relative value from the project root
elif [ -e "$repo/.venv" ] || [ -L "$repo/.venv" ]; then # -L: a broken link is this checkout's, not a reason to fall back
    venv=$repo/.venv
else
    venv=$main/.venv
fi
# Git Bash on Windows: work with the POSIX form of the path (C:\x or C:/x becomes /c/x, which PATH and the file
# tests need), and hand native programs (git, uv) the Windows form.
native() { printf '%s' "$1"; }
if command -v cygpath >/dev/null 2>&1; then
    venv=$(cygpath -u "$venv")
    native() { cygpath -m "$1"; }
fi
if [ -L "$venv" ] && [ ! -e "$venv" ]; then
    # uv sync refuses to replace a dangling link (os error 17), so `just setup` alone would fail here.
    echo "in-snapshot.sh: $venv is a broken symlink; remove it, then run \`just setup\`" >&2
    exit 1
fi
if [ -d "$venv/Scripts" ]; then bindir=$venv/Scripts; else bindir=$venv/bin; fi # uv's layout on Windows; elsewhere
export PATH="$bindir:$PATH"
tool=$1
command -v uv >/dev/null || { echo "in-snapshot.sh: uv is not on PATH (see .claude/recommended-tools.json)" >&2; exit 1; }
if [ "$tool" != uv ] && [ ! -x "$bindir/$tool" ] && [ ! -x "$bindir/$tool.exe" ]; then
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

git checkout-index --all --prefix="$(native "$snapshot")/"
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_COMMON_DIR GIT_PREFIX
git init --quiet "$(native "$snapshot")"
cd "$snapshot"
if [ "$tool" = ruff ]; then
    # Without any UV_* variable or uv.toml, which can change what the check inspects (UV_NO_DEV=1 makes it check
    # nothing) or what it expects (UV_PYTHON makes a correct environment look outdated).
    unset_uv=()
    for name in $(compgen -e); do case "$name" in UV_*) unset_uv+=(-u "$name") ;; esac; done
    if ! out=$(env ${unset_uv[@]+"${unset_uv[@]}"} UV_PROJECT_ENVIRONMENT="$(native "$venv")" \
        uv sync --no-config --locked --check --offline --inexact --only-group dev 2>&1); then
        printf '%s\n' "$out" >&2
        echo "in-snapshot.sh: the tools in $venv are not the ones the staged uv.lock pins, or uv.lock does not" \
            "match pyproject.toml; run \`just setup\` (after \`uv lock\` if pyproject.toml changed)" >&2
        exit 1
    fi
fi
"$@"
