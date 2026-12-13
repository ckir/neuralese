# Developer commands. `just` lists them; `just check` runs every gate type CI runs (CI also runs the tests on
# each supported Python version).
# `--locked`: a pyproject.toml change that uv.lock does not reflect fails here, as in CI, instead of
# silently rewriting uv.lock (run `uv lock` to update it on purpose).

default:
    @just --list

# Install the dev tools into .venv and the git pre-commit hook (lefthook.yml); git blame skips the formatting
# commits.
setup:
    uv sync --locked
    lefthook install
    git config blame.ignoreRevsFile .git-blame-ignore-revs

# Rewrite the code to the house style (format, then the lint rules ruff can fix safely).
fmt:
    uv run --locked ruff format
    uv run --locked ruff check --fix

# The lock file matches pyproject.toml.
lock:
    uv lock --check

# Lint and formatting, check only.
lint:
    uv run --locked ruff check
    uv run --locked ruff format --check

# Types in src/ (the [tool.ty.src] include).
types:
    uv run --locked ty check

# No secrets anywhere in the git history, with the gitleaks version CI pins (ci.yml), so both use the same rules.
secrets:
    @v=$(gitleaks version); [ "$v" = "8.30.1" ] || { echo "gitleaks $v installed; CI pins 8.30.1 (.claude/recommended-tools.json)"; exit 1; }
    gitleaks git --no-banner --redact --verbose .

# The test suite, spread over all cores one file per worker (module fixtures stay per file).
test *args:
    uv run --locked pytest -q -n auto --dist loadfile {{args}}

# Every gate, in the order CI runs them; stops at the first failure.
check: lock lint types secrets test

# Prove each gate fails on a planted violation, in a throwaway clone (needs network; a few minutes).
verify-gates:
    bash scripts/verify-gates.sh
