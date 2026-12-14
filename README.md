# Neuralese

> [!WARNING]
> **Deprecated (2026-12-15).** This repository is superseded by
> [neuralese-ng](https://github.com/ckir/neuralese-ng) and is no longer maintained. It is kept as the
> record of a closed proof of concept: the code, the v0.1.0 release and the recorded results in
> [`docs/measurements/`](docs/measurements/) stay as they were. neuralese-ng is a separate, work-in-progress project with a different design, not a drop-in replacement
> for this CLI.

Neuralese is the name for the numbers AI models use to talk to each other or to think: vectors that people
cannot read. This project is a translator for them, with a score for every translation. It scores each
translation against ground truth that does not come from the translator, and shows that score beside the
scores of trivial baselines and of a control made from meaningless vectors. The messages half trains two
agents that describe colours to each other through a vector of 16 numbers, trains two human-language
listeners on the Colors in Context corpus, and translates each agent message into a description that
people actually used for the same colour.

Everything runs on the CPU. Install with `uv sync`, run the tests with `uv run pytest -q`, and use the
commands as `uv run neuralese messages ...`. To work on the code, install [just](https://github.com/casey/just),
[lefthook](https://github.com/evilmartians/lefthook) and [gitleaks](https://github.com/gitleaks/gitleaks) (the
versions are in `.claude/recommended-tools.json`), then run `just setup` once (the dev tools and the
pre-commit hook) and `just check` before pushing (every gate CI runs). On Windows, use Git Bash. `just verify-gates`
proves every gate on Linux; CI (`platforms.yml`) proves the hook and `just check` on macOS and Windows. Trained parts go under `artifacts/messages/` (or under the
directory given with `--artifacts DIR`), which is not committed.

## Messages

### `neuralese messages train`

Trains the human listeners, then the agents, then the translator, each behind a stop gate. A failed gate
stops the later steps and says which one failed.

```
uv run neuralese messages train
uv run neuralese messages train --step agents
```

### `neuralese messages score`

Scores the translator against its baselines and controls on the development games and prints PASS or FAIL
with the reasons. `--final` scores the test games, once only; a second run is refused.

```
uv run neuralese messages score
uv run neuralese messages score --final --json
```

### `neuralese messages translate`

Translates one round into English. The round is three colours as `[hue, saturation, lightness]` and the
index of the target. Hue is a whole number from 0 to 359, saturation from 0 to 100, and lightness is 50.
Every two colours must be at least 3.5 apart in CIEDE2000, and the three must make a far, split or close
round. The agent speaks and the translator prints the description, how close it is, the condition of the
round, the agent seed, and the stored score if there is one. When the message is too far from every
description it prints `nothing readable`.

```
uv run neuralese messages translate --round '{"colours": [[10, 80, 50], [20, 80, 50], [200, 80, 50]], "target": 0}'
```

`--vector` translates a list of 16 numbers in place of the speaker's message. It needs `--round`, because
the round's contexts and decline cut-off decide what the vector means. The vector is matched as given: it is not rescaled to the length of the speaker's messages. `--seed` picks which of the agent
seeds 0, 1 and 2 reads the round (default 0), and `--json` prints one JSON object.

```
uv run neuralese messages translate --seed 1 --json \
  --round '{"colours": [[10, 80, 50], [20, 80, 50], [200, 80, 50]], "target": 0}' \
  --vector '[0.5, -1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]'
```

## Honest limits

- A good score means the translator is right about what the tests cover. It does not mean it reads everything the model is thinking.
- The messages half translates agents trained here on a colour game, not production AI systems.

## Releases

Versioned wheels, source distributions, and `SHA256SUMS.txt` are published on [GitHub Releases](https://github.com/ckir/neuralese/releases).

To install a released wheel with CPU `torch`:

```
sha256sum -c SHA256SUMS.txt --ignore-missing
uv pip install --extra-index-url https://download.pytorch.org/whl/cpu neuralese-X.Y.Z-py3-none-any.whl
```

To cut a release, bump `version` in `pyproject.toml`, run `uv lock` and `just check`, commit, and push a matching `vX.Y.Z` tag. `.github/workflows/release.yml` verifies tag-to-version parity, runs `.github/workflows/ci.yml`, builds and smoke-tests the wheel, and publishes the release (pre-release tags such as `v0.1.0rc1` or `v0.1.0-rc.1` are marked as pre-releases).
