#!/usr/bin/env bash
# Prove that every gate blocks what it exists to block.
#
# Works in a throwaway git worktree of HEAD with its own virtual environment, so the checkout you are
# working in is never touched. For each gate it first checks the gate PASSES on the clean tree (a gate
# that already fails proves nothing when it fails again), then plants one violation, runs the gate the
# way `just` and the git hooks run it, and requires that it FAILS and names the planted violation.
# A planted secret is generated at run time, so no secret-shaped text is ever committed here.
set -uo pipefail

repo=$(git rev-parse --show-toplevel)
work=$(mktemp -d "${TMPDIR:-/tmp}/verify-gates.XXXXXX")
tree="$work/tree"
cleanup() {
    git -C "$repo" worktree remove --force "$tree" >/dev/null 2>&1
    rm -rf "$work"
}
trap cleanup EXIT

git -C "$repo" worktree add --quiet --detach "$tree" HEAD
cd "$tree" || exit 2
export UV_PROJECT_ENVIRONMENT="$work/venv"
uv sync --locked --quiet || { echo "verify-gates: uv sync failed"; exit 2; }

failures=0
pass() { printf '  ok    %s\n' "$1"; }
fail() { printf '  FAIL  %s\n' "$1"; failures=$((failures + 1)); }

reset_tree() {
    git checkout --quiet -- .
    git clean -fdq
    git reset --quiet
}

# expect_pass <label> <command...>: the gate passes on the clean tree.
expect_pass() {
    local label=$1; shift
    if out=$("$@" 2>&1); then pass "$label passes on the clean tree"; else
        fail "$label FAILS on the clean tree (fix that first):"; printf '%s\n' "$out" | tail -5 | sed 's/^/        /'
    fi
}

# expect_block <label> <marker> <command...>: the gate fails and its output names <marker>.
expect_block() {
    local label=$1 marker=$2; shift 2
    if out=$("$@" 2>&1); then
        fail "$label: the gate PASSED with the violation planted"
    elif grep -qF -- "$marker" <<<"$out"; then
        pass "$label: blocked, and names $marker"
    else
        fail "$label: failed, but its output does not name $marker:"; printf '%s\n' "$out" | tail -5 | sed 's/^/        /'
    fi
    reset_tree
}

planted=src/neuralese/_planted_violation.py

echo "Clean tree:"
expect_pass "just lock" just lock
expect_pass "just lint" just lint
expect_pass "just types" just types
expect_pass "just secrets" just secrets

echo "Planted violations:"
printf 'import os\n' > "$planted"
expect_block "lint: an unused import" "F401" just lint

printf 'import os  # noqa\n' > "$planted"
expect_block "lint: a blanket noqa" "PGH004" just lint

printf 'X: int = "a"  # type: ignore\n' > "$planted"
expect_block "lint: a blanket type: ignore" "PGH003" just lint

printf 'X = {  "a":1}\n' > "$planted"
expect_block "format: unformatted code" "_planted_violation.py" just lint

printf 'X: int = "a"\n' > "$planted"
expect_block "types: a str assigned to an int" "invalid-assignment" just types

sed -i 's/^dependencies = \[/dependencies = [\n    "six",/' pyproject.toml
expect_block "lock: a dependency added without locking" "lock" just lock

printf 'def test_planted_failure():\n    assert 1 == 2\n' > tests/test_zz_planted.py
expect_block "tests: a failing test" "test_planted_failure" just test tests/test_zz_planted.py

token="ghp_$(head -c 4096 /dev/urandom | tr -dc 'A-Za-z0-9' | head -c 36)"
printf 'TOKEN = "%s"\n' "$token" > "$planted"
git add "$planted"
expect_block "pre-commit hook: a staged secret" "github-pat" lefthook run pre-commit

printf 'import os\n' > "$planted"
git add "$planted"
expect_block "pre-commit hook: a staged lint error" "F401" lefthook run pre-commit

# `just secrets` scans committed history, so plant the secret in a throwaway repository, not this one.
leak="$work/leak"
git init --quiet "$leak"
cp justfile "$leak/"
printf 'TOKEN = "%s"\n' "$token" > "$leak/config.py"
git -C "$leak" add config.py justfile
git -C "$leak" -c user.name=verify -c user.email=verify@example.invalid commit --quiet -m planted
expect_block "secrets: a committed secret in the history" "github-pat" just --justfile "$leak/justfile" --working-directory "$leak" secrets

if [ "$failures" -gt 0 ]; then
    echo "verify-gates: $failures check(s) failed"
    exit 1
fi
echo "verify-gates: every gate blocks its planted violation"
