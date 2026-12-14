# Release Distribution Workflow Design

Date: 2026-12-14

## Intent and Why

`neuralese` is currently not published to [GitHub Releases](https://github.com/ckir/neuralese/releases). The goal is to publish versioned Python distribution artifacts (wheel, sdist, and SHA-256 checksums) to GitHub Releases whenever a release tag is pushed, using the same quality gates and reproducibility standards as the rest of the repository.

## Goals, Non-Goals, Anti-Goals

- **Goals:**
  - Publish a GitHub Release at `ckir/neuralese/releases` when a `v*` tag is pushed.
  - Attach the built Python wheel (`.whl`), source distribution (`.tar.gz`), and `SHA256SUMS.txt`.
  - Guarantee that only commits passing all CI gates (lock, lint, format, types, secrets, tests) and a clean-environment wheel install smoke test can be published.
  - Verify the pushed tag matches `project.version` in `pyproject.toml`.
  - Generate release notes automatically via GitHub's release notes generator.
- **Non-goals:**
  - Publishing to PyPI.
  - Building standalone OS binaries (e.g., PyInstaller/Nuitka).
  - Bundling trained `artifacts/messages/` files in releases.
  - Maintaining a `CHANGELOG.md` or automated release-PR bot.
- **Anti-goals:**
  - Duplicating CI gate definitions between `ci.yml` and `release.yml` so they can drift.
  - Publishing unverified artifacts or using unpinned third-party GitHub Actions.

## Constraints

- Build backend is `uv_build` (`pyproject.toml`), with `torch` sourced from `pytorch-cpu` via `[tool.uv.sources]`.
- All GitHub Actions must be pinned to full commit SHAs (matching `.github/workflows/ci.yml`).
- Workflow permissions must follow least privilege (`contents: read` by default; `contents: write` only on the publish job).
- Must not silently modify `uv.lock` (`--locked` everywhere).

## Approaches Considered

1. **Tag-triggered (`v*`) with reusable CI gates, wheel smoke test, and auto-generated notes (Chosen):** Push a `vX.Y.Z` tag after bumping `pyproject.toml`. `release.yml` checks tag-to-version parity, calls `ci.yml` via `workflow_call`, builds with `uv build`, generates `SHA256SUMS.txt`, smoke-tests the wheel in a clean environment, and publishes to GitHub Releases with `--generate-notes`. Simple, zero extra files or bot commits, and gates stay in one place.
2. **Tag-triggered (`v*`) with `CHANGELOG.md` and draft releases:** Same pipeline, but extracts notes from `CHANGELOG.md` and creates a draft release for manual publishing. Rejected because it adds ongoing changelog maintenance and a manual UI step not needed here.
3. **Automated release-PR workflow (e.g., Release Please):** Bot opens release PRs from conventional commits. Rejected as unnecessary ceremony and third-party dependency for this repo.

## Decided Design

- **Trigger:** `.github/workflows/release.yml` runs on `push` of tags matching `v*`.
- **CI reuse:** Add `workflow_call` trigger to `.github/workflows/ci.yml` so `release.yml` invokes it as a prerequisite job.
- **Version check:** Fail fast if `GITHUB_REF_NAME` (`vX.Y.Z`) does not equal `v` + `project.version` from `pyproject.toml`.
- **Build & verify:** Run `uv build`, compute `SHA256SUMS.txt` over `dist/*`, and smoke-test installing the built wheel in an isolated environment (`neuralese --help`).
- **Publish:** Create the GitHub Release using `gh release create` with `--generate-notes` and attach `dist/*.whl`, `dist/*.tar.gz`, and `dist/SHA256SUMS.txt` (pre-release flag automatically set if tag contains `-`).

## Left to the Builder

- Exact job layout, runner/action SHA pins, and artifact handoff between build and publish jobs.
- Exact smoke-test invocation (handling `pytorch-cpu` index during isolated install).
- Documenting how to cut a release and install from a GitHub Release in `README.md`.
