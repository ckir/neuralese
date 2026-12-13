#!/usr/bin/env bash
# Prove that every gate blocks what it exists to block.
#
# Works in a throwaway CLONE of HEAD (its own .git: planted objects and installed hooks never reach this
# repository) with its own virtual environment. For each gate it first checks the gate PASSES on the clean
# tree (a gate that already fails proves nothing when it fails again), then plants one violation, runs the
# gate the way `just` and the git pre-commit hook run it, and requires that it FAILS and names the planted violation.
# A planted secret is generated at run time, so no secret-shaped text is ever committed here.
# Needs network (uv sync, and uv lock of a planted dependency) and takes a few minutes. Linux only (GNU sed -i,
# sha256sum, symlinks); on Windows and macOS, scripts/platform-proof.sh proves the hook and `just check` (CI runs
# it there in platforms.yml).
set -uo pipefail

repo=$(git rev-parse --show-toplevel)
head=$(git -C "$repo" rev-parse HEAD)
work=$(mktemp -d "${TMPDIR:-/tmp}/verify-gates.XXXXXX")
tree="$work/tree"
trap 'rm -rf "$work"' EXIT

git clone --quiet "$repo" "$tree"
cd "$tree" || exit 2
git checkout --quiet --detach "$head"
git config user.name verify-gates
git config user.email verify-gates@example.invalid
export UV_PROJECT_ENVIRONMENT="$work/venv"
uv sync --locked --quiet || { echo "verify-gates: uv sync failed"; exit 2; }
# A fingerprint of every file in the environment, to prove the hook never changes it.
environment() { find "$UV_PROJECT_ENVIRONMENT" -path '*/__pycache__' -prune -o -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum; }

failures=0
pass() { printf '  ok    %s\n' "$1"; }
fail() { printf '  FAIL  %s\n' "$1"; failures=$((failures + 1)); }

# Back to the clean commit: unstage first, so a staged new file is untracked before git clean runs.
reset_tree() {
    git reset --quiet --hard "$head"
    git clean -fdq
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
add_dependency() { sed -i 's/^dependencies = \[/dependencies = [\n    "six",/' pyproject.toml; }
drift="needs to be updated"   # uv's own words for a lock that does not match pyproject.toml

echo "Clean tree:"
expect_pass "just lock" just lock
expect_pass "just lint" just lint
expect_pass "just types" just types
expect_pass "just secrets" just secrets
expect_pass "pre-commit hook (nothing staged)" lefthook run pre-commit

echo "Planted violations, just:"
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

add_dependency
expect_block "lock: a dependency added without locking" "$drift" just lock

add_dependency
expect_block "tests: run with an unlocked dependency" "$drift" just test tests/test_pins.py

printf 'def test_planted_failure():\n    assert 1 == 2\n' > tests/test_zz_planted.py
expect_block "tests: a failing test" "test_planted_failure" just test tests/test_zz_planted.py

echo "Planted violations, pre-commit hook:"
reset_tree
uv sync --locked --quiet # the just recipes above may have re-recorded the editable install; start the hook from a synced state
environment_before=$(environment)
token="ghp_$(head -c 4096 /dev/urandom | tr -dc 'A-Za-z0-9' | head -c 36)"
printf 'TOKEN = "%s"\n' "$token" > "$planted"
git add "$planted"
expect_block "pre-commit: a staged secret" "github-pat" lefthook run pre-commit

printf 'import os\n' > "$planted"
git add "$planted"
expect_block "pre-commit: a staged lint error" "F401" lefthook run pre-commit

printf 'X = {  "a":1}\n' > "$planted"
git add "$planted"
expect_block "pre-commit: a staged unformatted file" "_planted_violation.py" lefthook run pre-commit

printf 'import os\n' > "$planted"
git add "$planted"
printf 'X = 1\n' > "$planted"
expect_block "pre-commit: a staged error with an unstaged fix on disk" "F401" lefthook run pre-commit

printf 'import os\n' > "$planted"
git add "$planted"
rm "$planted"
expect_block "pre-commit: a staged error in a file deleted on disk" "F401" lefthook run pre-commit

printf 'X = 1\n' > "$planted"
git add "$planted"
printf 'import os\n' > "$planted"
expect_pass "pre-commit hook (clean staged file, unstaged error on disk)" lefthook run pre-commit
reset_tree

printf 'X = 1\n' > "$planted"
git add "$planted"
sed -i 's/^line-length = 120$/line-length = 300/' pyproject.toml
printf 'X = "%s"\n' "$(printf 'a%.0s' {1..150})" > "$planted"
git add "$planted"
expect_block "pre-commit: a long line passed only by an unstaged config edit" "E501" lefthook run pre-commit

mkdir -p mutants
printf 'import os\n' > mutants/planted.py
git add --force mutants/planted.py
expect_pass "pre-commit hook (a force-added file under an ignored path, which ruff skips as in CI)" lefthook run pre-commit
reset_tree

add_dependency
git add pyproject.toml
expect_block "pre-commit: a staged dependency without a lock" "$drift" lefthook run pre-commit
add_dependency
git add pyproject.toml
expect_block "pre-commit: a staged dependency without a lock (the ruff commands name uv lock)" "after \`uv lock\`" lefthook run pre-commit

add_dependency
uv lock --quiet || { echo "verify-gates: uv lock failed (network?), cannot plant an updated lock"; exit 2; }
git add pyproject.toml
expect_block "pre-commit: a staged dependency whose new lock is not staged" "$drift" lefthook run pre-commit

echo "Planted violations, real commits through the installed hook:"
lefthook install >/dev/null
printf 'import os\n' > "$planted"
git add "$planted"
expect_block "git commit: a staged lint error" "F401" git commit --quiet -m planted

printf '\n[tool.ruff.format]\nquote-style = "single"\n' >> pyproject.toml
git add pyproject.toml
expect_block "git commit: a staged format setting that would reformat the code" "files would be reformatted" git commit --quiet -m planted

printf 'X = 1\n' > "$planted"
git add "$planted"
git commit --quiet --no-verify -m planted
printf 'import os\n' > "$planted" # only the index git builds for -a holds the error
expect_block "git commit -a: a lint error only in the unstaged edit -a commits" "F401" git commit --quiet -a -m planted

ln -s "$UV_PROJECT_ENVIRONMENT" .venv # the main checkout's environment, as `just setup` makes it
git worktree add --quiet --detach "$work/linked" "$head"
linked() { env -u UV_PROJECT_ENVIRONMENT git -C "$work/linked" "$@"; }
reset_linked() { git -C "$work/linked" reset --quiet --hard "$head"; } # expect_block resets only the main tree
printf 'import os\n' > "$work/linked/$planted"
git -C "$work/linked" add "$planted"
expect_block "git commit in a linked worktree without its own .venv" "F401" linked commit --quiet -m planted
reset_linked
printf 'X = 1\n' > "$work/linked/$planted"
git -C "$work/linked" add "$planted"
expect_pass "git commit in a linked worktree (clean file)" linked commit --quiet -m planted
reset_linked
ln -s "$work/no-such-venv" "$work/linked/.venv"
printf 'X = 1\n' > "$work/linked/$planted"
git -C "$work/linked" add "$planted"
expect_block "git commit in a linked worktree whose .venv is a broken symlink" "broken symlink" linked commit --quiet -m planted
rm "$work/linked/.venv"
reset_linked
printf 'X = 1\n' > "$planted"
git add "$planted"
expect_pass "git commit with UV_PYTHON naming another Python (a correct environment)" env UV_PYTHON=3.12 git commit --quiet -m planted
reset_tree
environment_after_hooks=$(environment)

# An environment whose ruff is not the one uv.lock pins (a stale .venv after switching branches, or a linked
# worktree using the main checkout's): the hook stops instead of reporting another ruff's verdict.
pinned=$("$UV_PROJECT_ENVIRONMENT/bin/ruff" --version | cut -d' ' -f2)
other=0.17.6; [ "$pinned" = "$other" ] && other=0.17.5
VIRTUAL_ENV=$UV_PROJECT_ENVIRONMENT uv pip install --quiet "ruff==$other" || { echo "verify-gates: uv pip install failed (network?), cannot plant a stale ruff"; exit 2; }
skew="not the ones the staged uv.lock pins"
printf 'X = 1\n' > "$planted"
git add "$planted"
expect_block "git commit with a stale environment (ruff $other, uv.lock pins $pinned)" "$skew" git commit --quiet -m planted
printf 'X = 1\n' > "$planted"
git add "$planted"
expect_block "git commit with a stale environment and UV_NO_DEV=1" "$skew" env UV_NO_DEV=1 git commit --quiet -m planted
printf 'X = 1\n' > "$work/linked/$planted"
git -C "$work/linked" add "$planted"
expect_block "git commit in a linked worktree using the main checkout's stale environment" "$skew" linked commit --quiet -m planted
git worktree remove --force "$work/linked"
rm .venv
rm -f .git/hooks/pre-commit
uv sync --locked --quiet

echo "Planted violations, history:"
printf 'TOKEN = "%s"\n' "$token" > "$planted"
git add "$planted"
git commit --quiet --no-verify -m planted
expect_block "secrets: a committed secret in the history" "github-pat" just secrets

echo "Side effects:"
if [ "$environment_after_hooks" = "$environment_before" ]; then
    pass "the pre-commit hook left the virtual environment unchanged (every file, hashed)"
else
    fail "the virtual environment changed while the pre-commit hook ran"
fi

if [ "$failures" -gt 0 ]; then
    echo "verify-gates: $failures check(s) failed"
    exit 1
fi
echo "verify-gates: every gate blocks its planted violation"
