#!/usr/bin/env bash
# Proves on THIS platform that `just setup` and `just check` work and that the installed pre-commit hook passes a
# clean commit, blocks a lint error (staged, through `git commit -a`, in a linked worktree, and with
# UV_PROJECT_ENVIRONMENT naming the environment) and stops on an environment whose ruff is not the one uv.lock pins.
# CI runs it on Windows (Git Bash, which is what lefthook runs hooks with there) and macOS (platforms.yml); the
# fuller scripts/verify-gates.sh is Linux-only (GNU sed and find, symlinks).
#
# Works in a throwaway CLONE of HEAD with the clone's own .venv, made by `just setup` as a developer would, so it
# never touches this checkout or its environment. Needs network (uv sync, and one older ruff) and just, lefthook,
# gitleaks 8.30.1 and uv on PATH. Takes several minutes (`just check` runs the whole test suite).
set -uo pipefail

src=$(git rev-parse --show-toplevel) || exit 2
head=$(git -C "$src" rev-parse HEAD) || exit 2
work=$(mktemp -d "${TMPDIR:-/tmp}/platform-proof.XXXXXX") || exit 2
trap 'rm -rf "$work"' EXIT
git clone --quiet --no-hardlinks "$src" "$work/tree" || exit 2
cd "$work/tree" || exit 2
git checkout --quiet --detach "$head" || exit 2
git config user.name platform-proof
git config user.email platform-proof@example.invalid
unset UV_PROJECT_ENVIRONMENT VIRTUAL_ENV # the clone's own .venv, as on a developer's machine

failures=0
pass() { printf '  ok    %s\n' "$1"; }
fail() { printf '  FAIL  %s\n' "$1"; failures=$((failures + 1)); }

# expect_pass <label> <command...>
expect_pass() {
    local label=$1; shift
    if out=$("$@" 2>&1); then pass "$label"; else
        fail "$label FAILED:"
        printf '%s\n' "$out" | grep -E '^(FAILED|ERROR) ' | sed 's/^/        /' # every failing test, not just the tail
        printf '%s\n' "$out" | tail -15 | sed 's/^/        /'
    fi
}

# expect_block <label> <marker> <command...>: the command fails and its output names <marker>; then back to HEAD.
expect_block() {
    local label=$1 marker=$2; shift 2
    if out=$("$@" 2>&1); then
        fail "$label: PASSED with the violation planted"
    elif grep -qF -- "$marker" <<<"$out"; then
        pass "$label: blocked, and names $marker"
    else
        fail "$label: failed, but its output does not name $marker:"; printf '%s\n' "$out" | tail -15 | sed 's/^/        /'
    fi
    git reset --quiet --hard HEAD
    git clean -fdq
}

echo "Setup:"
expect_pass "just setup" just setup
[ "$failures" -eq 0 ] || { echo "platform-proof: setup failed, nothing else can be checked"; exit 1; }
expect_pass "just check" just check

echo "The installed pre-commit hook:"
planted=src/neuralese/_platform_proof.py
printf 'X = 1\n' > "$planted"
git add "$planted"
expect_pass "git commit of a clean file" git commit --quiet -m proof

printf 'import os\n' > "$planted"
git add "$planted"
expect_block "git commit of a staged lint error" "F401" git commit --quiet -m proof

printf 'import os\n' > "$planted" # only the index git builds for -a holds the error; the committed file is clean
expect_block "git commit -a of a lint error in the unstaged edit" "F401" git commit --quiet -a -m proof

git worktree add --quiet --detach "$work/linked" HEAD # shares the hook, has no .venv: the main checkout's is used
printf 'import os\n' > "$work/linked/$planted"
git -C "$work/linked" add "$planted"
expect_block "git commit of a staged lint error in a linked worktree" "F401" git -C "$work/linked" commit --quiet -m proof
git -C "$work/linked" reset --quiet --hard HEAD
printf 'X = 3\n' > "$work/linked/$planted"
git -C "$work/linked" add "$planted"
expect_pass "git commit of a clean file in a linked worktree" git -C "$work/linked" commit --quiet -m proof
git worktree remove --force "$work/linked"

# UV_PROJECT_ENVIRONMENT in the platform's own absolute form (a drive-letter path on Windows) names the environment
# the hook uses: F401 is named only if ruff ran from it.
if command -v cygpath >/dev/null 2>&1; then env_path=$(cygpath -w "$PWD/.venv"); else env_path=$PWD/.venv; fi
printf 'import os\n' > "$planted"
git add "$planted"
expect_block "git commit of a staged lint error with UV_PROJECT_ENVIRONMENT=$env_path" "F401" \
    env UV_PROJECT_ENVIRONMENT="$env_path" git commit --quiet -m proof

if [ -d .venv/Scripts ]; then bindir=.venv/Scripts; else bindir=.venv/bin; fi
pinned=$("$bindir/ruff" --version | cut -d' ' -f2)
other=0.17.6; [ "$pinned" = "$other" ] && other=0.17.5
uv pip install --quiet --python .venv "ruff==$other" || { echo "platform-proof: uv pip install failed (network?)"; exit 2; }
printf 'X = 2\n' > "$planted"
git add "$planted"
expect_block "git commit with a stale environment (ruff $other, uv.lock pins $pinned)" \
    "not the ones the staged uv.lock pins" git commit --quiet -m proof

if [ "$failures" -eq 0 ]; then echo "platform-proof: every check passed on $(uname -s)"; else
    echo "platform-proof: $failures check(s) failed on $(uname -s)"; exit 1
fi
