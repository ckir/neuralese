# Developer commands. `just` lists them; `just check` runs every gate CI runs.

default:
    @just --list

# Install the dev tools into .venv and the git hooks (lefthook.yml); git blame skips the formatting commits.
setup:
    uv sync
    lefthook install
    git config blame.ignoreRevsFile .git-blame-ignore-revs

# Rewrite the code to the house style (format, then the lint rules ruff can fix safely).
fmt:
    uv run ruff format
    uv run ruff check --fix

# The lock file matches pyproject.toml.
lock:
    uv lock --check

# Lint and formatting, check only.
lint:
    uv run ruff check
    uv run ruff format --check

# Types in src/ (the [tool.ty.src] include).
types:
    uv run ty check

# No secrets anywhere in the git history.
secrets:
    gitleaks git --no-banner --redact --verbose .

# The test suite, spread over all cores one file per worker (module fixtures stay per file).
test *args:
    uv run pytest -q -n auto --dist loadfile {{args}}

# Every gate, in the order CI runs them; stops at the first failure.
check: lock lint types secrets test

# Prove each gate fails on a planted violation, in a throwaway worktree.
verify-gates:
    bash scripts/verify-gates.sh
