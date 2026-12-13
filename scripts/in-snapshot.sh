#!/usr/bin/env bash
# Run a command inside a temporary copy of the staged index or of one commit, so a git hook checks exactly
# what is being committed or pushed, whatever else is on disk (unstaged edits, untracked files).
# Usage: in-snapshot.sh index|<commit> <command...>
#
# The command runs with the copy as its working directory and the project's virtual environment
# (UV_PROJECT_ENVIRONMENT, else .venv) first on PATH, so it calls ruff, ty and uv directly: `uv run --project`
# would read pyproject.toml from disk and re-sync the environment from it. For ty it also gets ENV_STUB, an
# empty environment, and SITE_PACKAGES, the real one's packages: `ty check --python "$ENV_STUB"
# --extra-search-path "$SITE_PACKAGES"` sees the installed packages but not the editable install's .pth file,
# which would put src/ from disk on the search path.
set -euo pipefail
source=$1
shift
repo=$(git rev-parse --show-toplevel)
venv=${UV_PROJECT_ENVIRONMENT:-$repo/.venv}
parent=${TMPDIR:-/tmp}

# Each copy is removed on exit. One left behind by a hard kill (lefthook kills its jobs with SIGKILL when
# interrupted without a terminal) is removed by a later run once it is an hour old.
find "$parent" -maxdepth 1 -name 'neuralese-snapshot.*' -mmin +60 -exec rm -rf {} + 2>/dev/null || true
snapshot=$(mktemp -d "$parent/neuralese-snapshot.XXXXXX")
trap 'rm -rf "$snapshot"' EXIT

if [ "$source" = index ]; then
    # The index git is committing: during `git commit -a` or `git commit <path>` git points GIT_INDEX_FILE at it.
    git checkout-index --all --prefix="$snapshot/tree/"
else
    # read-tree + checkout-index rather than git archive, which applies export-ignore and export-subst.
    GIT_INDEX_FILE="$snapshot/index" git read-tree "$source"
    GIT_INDEX_FILE="$snapshot/index" git checkout-index --all --prefix="$snapshot/tree/"
fi

site=$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
mkdir -p "$snapshot/env/${site#"$venv"/}"
cp "$venv/pyvenv.cfg" "$snapshot/env/"
export PATH="$venv/bin:$PATH" ENV_STUB="$snapshot/env" SITE_PACKAGES="$site"

cd "$snapshot/tree"
"$@"
