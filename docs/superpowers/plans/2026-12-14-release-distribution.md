# Release Distribution Workflow Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a tag-triggered GitHub Actions release workflow that verifies CI gates and tag-to-version parity, builds and smoke-tests the `neuralese` wheel and sdist, and publishes them with `SHA256SUMS.txt` to GitHub Releases.

**Architecture:** Add `workflow_call` to `.github/workflows/ci.yml` so `.github/workflows/release.yml` reuses all existing CI gates and tests verbatim. On `v*` tag pushes, `release.yml` runs `verify-version` and `ci` in parallel, then `build` (with `contents: read`) builds `dist/*.whl` and `dist/*.tar.gz`, writes `dist/SHA256SUMS.txt`, and smoke-tests the wheel in a clean environment; finally `publish` (with `contents: write`) verifies checksums and creates the GitHub Release via `gh release create --generate-notes`.

**Tech Stack:** GitHub Actions (full-SHA pinned actions), `uv` (`uv_build`), Python 3.12+ (`tomllib`), GitHub CLI (`gh`).

**Spec:** [2026-12-14-release-distribution-design.md](file:///home/user/Development/Python/neuralese/docs/superpowers/specs/2026-12-14-release-distribution-design.md)

## Global Constraints

- Build backend is `uv_build` (`pyproject.toml`), with `torch` sourced from `pytorch-cpu` via `[tool.uv.sources]`.
- All GitHub Actions must be pinned to full commit SHAs (matching `.github/workflows/ci.yml`).
- Workflow permissions must follow least privilege (`contents: read` at workflow level; `contents: write` only on `publish`).
- Must not silently modify `uv.lock` (`--locked` everywhere).

## Review Focus

- **Tag/version mismatch:** Pushing `v0.2.0` while `pyproject.toml` still has `version = "0.1.0"` must fail fast in `verify-version` before building or publishing.
- **Pre-release tags:** Pushing `v0.1.0-rc.1` must set `--prerelease` on `gh release create` (and still match `version = "0.1.0-rc.1"` or PEP 440 equivalent—exact `v{project.version}` check).
- **Wheel install without `pyproject.toml`:** Smoke-testing the wheel must run outside the repo directory (e.g. from `/tmp`) with `--extra-index-url https://download.pytorch.org/whl/cpu` so it proves the built wheel installs cleanly on its own.
- **Checksum integrity:** `SHA256SUMS.txt` must record basenames (not `dist/...` paths) so `sha256sum -c SHA256SUMS.txt` works inside `dist/` both in `publish` and for end users downloading the release assets.
- **Existing CI unchanged:** Adding `workflow_call` to `ci.yml` must not alter its `push` or `pull_request` triggers, concurrency, or permissions.

---

### Task 1: Reusable CI and GitHub Release Workflow

**Files:**
- Modify: `.github/workflows/ci.yml:4-8`
- Create: `.github/workflows/release.yml`

**Interfaces:**
- Consumes: `.github/workflows/ci.yml` (via `workflow_call`), `pyproject.toml` (`project.version`), `uv build`.
- Produces: `.github/workflows/release.yml` triggered on `push.tags: ["v*"]`, publishing `dist/*.whl`, `dist/*.tar.gz`, and `dist/SHA256SUMS.txt` to GitHub Releases.

- [ ] **Step 1: Add `workflow_call` to `.github/workflows/ci.yml`**

Under `on:` in `.github/workflows/ci.yml`, add `workflow_call:` alongside `push:` and `pull_request:`. Leave all jobs, permissions, and pinned action SHAs unchanged.

- [ ] **Step 2: Create `.github/workflows/release.yml`**

Create `.github/workflows/release.yml` with:
- `name: release`
- `on: { push: { tags: ["v*"] } }`
- `permissions: { contents: read }`
- `concurrency: { group: release-${{ github.ref }}, cancel-in-progress: false }`
- Job `verify-version` (`runs-on: ubuntu-latest`, `timeout-minutes: 5`):
  - `actions/checkout` (same SHA as `ci.yml`).
  - Run `python3` using `tomllib` to assert `f"v{data['project']['version']}" == os.environ["GITHUB_REF_NAME"]`, printing both values on mismatch and exiting non-zero.
- Job `ci`:
  - `uses: ./.github/workflows/ci.yml`
- Job `build` (`needs: [verify-version, ci]`, `runs-on: ubuntu-latest`, `timeout-minutes: 15`):
  - `actions/checkout` and `astral-sh/setup-uv` (same SHAs as `ci.yml`, `enable-cache: true`).
  - `uv build` (produces `dist/*.whl` and `dist/*.tar.gz`).
  - Generate checksums with basenames: `(cd dist && sha256sum *.whl *.tar.gz > SHA256SUMS.txt)`.
  - Smoke-test the wheel from `/tmp` in a fresh venv:
    `uv venv /tmp/smoke && uv pip install --python /tmp/smoke/bin/python --extra-index-url https://download.pytorch.org/whl/cpu dist/*.whl && (cd /tmp && /tmp/smoke/bin/neuralese --help)`.
  - Upload `dist/*` as artifact `release-dist` using `actions/upload-artifact` pinned to its full commit SHA.
- Job `publish` (`needs: [build]`, `runs-on: ubuntu-latest`, `timeout-minutes: 10`, `permissions: { contents: write }`):
  - Download `release-dist` into `dist/` using `actions/download-artifact` pinned to its full commit SHA.
  - Verify checksums: `(cd dist && sha256sum -c SHA256SUMS.txt)`.
  - Publish with `GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}`: set `--prerelease` if `[[ "$GITHUB_REF_NAME" == *-* ]]`, then run `gh release create "$GITHUB_REF_NAME" dist/*.whl dist/*.tar.gz dist/SHA256SUMS.txt --generate-notes "${EXTRA_ARGS[@]}"`.

- [ ] **Step 3: Verify locally**

Run:
1. `uv run python -c "import yaml, pathlib; [yaml.safe_load(pathlib.Path(p).read_text()) for p in ('.github/workflows/ci.yml', '.github/workflows/release.yml')]"` (or `python3 -c` if PyYAML is installed; verify both workflow files parse cleanly).
2. Local build + checksum + smoke test:
   ```bash
   rm -rf dist /tmp/smoke
   uv build
   (cd dist && sha256sum *.whl *.tar.gz > SHA256SUMS.txt && sha256sum -c SHA256SUMS.txt)
   uv venv /tmp/smoke
   uv pip install --python /tmp/smoke/bin/python --extra-index-url https://download.pytorch.org/whl/cpu dist/*.whl
   (cd /tmp && /tmp/smoke/bin/neuralese --help)
   rm -rf dist /tmp/smoke
   ```
   Expected: `SHA256SUMS.txt` validates `OK` for both `.whl` and `.tar.gz`, and `neuralese --help` prints CLI usage and exits `0`.
3. `just check`
   Expected: All gates and tests pass.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/specs/2026-12-14-release-distribution-design.md docs/superpowers/plans/2026-12-14-release-distribution.md .github/workflows/ci.yml .github/workflows/release.yml
git commit -m "ci: add tag-triggered GitHub Releases workflow"
```

---

### Task 2: Document Release and Install Steps in `README.md`

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: Release workflow behavior from Task 1 (tag format `vX.Y.Z`, wheel + `SHA256SUMS.txt` on GitHub Releases, `pytorch-cpu` index).
- Produces: Concise install-from-release and cut-a-release documentation in `README.md`.

- [ ] **Step 1: Add a `Releases` section to `README.md`**

Add a short `## Releases` section at the bottom of `README.md` covering:
- Installing a released wheel with `uv` (or `pip`) using `--extra-index-url https://download.pytorch.org/whl/cpu` and verifying `SHA256SUMS.txt`.
- Cutting a release: bump `version` in `pyproject.toml`, commit, and push a matching `vX.Y.Z` tag; `.github/workflows/release.yml` runs CI, builds and smoke-tests the wheel, and publishes to `https://github.com/ckir/neuralese/releases`.

- [ ] **Step 2: Run `just check`**

Run: `just check`
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: document GitHub Release install and release process"
```
