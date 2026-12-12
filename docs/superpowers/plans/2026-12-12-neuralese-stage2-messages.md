# Neuralese stage 2 (messages) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train two agents that talk about colours through a continuous vector, train two human-language listeners on the Colors in Context corpus, translate agent messages into descriptions people used by belief matching, and score the translation against baselines and controls with the stage 1 scoring core.

**Architecture:** A new sub-package `neuralese.messages`. Pure data code (corpus, colour maths, contexts) sits apart from the three small PyTorch models (human listener, speaker, agent listener). The translator, the baselines and the scoring are functions over saved models and the corpus. One command group, `neuralese messages train | score | translate`, drives it. The stage 1 scoring core (`neuralese.scoring`) is reused unchanged.

**Tech Stack:** Python 3.14, uv, PyTorch 2.15.0 CPU build, pytest. No new library.

**Spec:** `docs/superpowers/specs/2026-12-10-neuralese-translator-design.md`, section "Stage 2: messages" (lines 193-270) and the stage 1 rules it relies on (lines 156-191). The decisions below were settled with the owner on 2026-12-12 after an agy consult; they are recorded in "Decisions" and must not be re-opened by an implementer.

## Global Constraints

- Runtime libraries: `torch` and `transformers` only (this stage uses only `torch` and the standard library). Dev: `pytest` only. Any other library is a design change for the owner.
- All messages networks run in `float32` on the CPU.
- Stay under 10 GB resident memory; no step may take more than about an hour on this machine (8 cores, no GPU).
- The corpus is fetched with `fetch.fetch_pinned(pins.CORPUS_URL, pins.CORPUS_SHA256, "filteredCorpus.csv")` and never committed. Trained parts go under `artifacts/messages/` (git-ignored by the existing `artifacts/` line in `.gitignore`).
- Every saved part is written beside a `records.StoredRecord` and loaded through `records.check_record`.
- Unit tests run offline on a small synthetic corpus written by a test helper; the only test that reads the real corpus skips when it is not cached.
- Test command for every task: `uv run pytest -q`. A task is done only when the last line reports passes and no failures or errors (baseline at the start of this plan: `628 passed, 1 skipped`), and every test named in the task appears in `uv run pytest -q --collect-only`.
- Timing figures are taken only by the top-level session (Tasks 5, 7, 12), never a subagent: field checked clear, run backgrounded, no tool calls until it finishes, two runs, quoted as a range.
- Branch `feat/stage2-messages` from `main` at 9bc1018. Commit after every task. Nothing is pushed or merged without the owner.

### Measured facts this plan relies on (2026-12-12, pinned corpus; scripts in `.clavity/scratch/neuralese-stage2-plan/`)

- 57,946 rows, 36 columns; `role` is `speaker` (53,365) or `listener` (4,581); 47,041 rounds in 948 games; 47 rounds have no speaker line; 4,833 have several (no two lines of a round share a `msgTime`). Every round-level column is identical on all rows of a round.
- Colour columns: `clickCol{H,S,L}`, `alt1Col{H,S,L}`, `alt2Col{H,S,L}`, with `clickStatus`, `alt1Status`, `alt2Status` in {`target`, `distr1`, `distr2`}. `click...` is the colour the human listener clicked, and it is the target in 90.0% of rounds: slot order leaks the answer, so no model may ever see the colours in corpus slot order.
- L is always 50; S is 0..99; H is 0..359. `condition` is `far` (15,791 rounds), `split` (15,703) or `close` (15,547); human success 97.0% / 89.7% / 83.3%; `outcome` is the string `true` or `false`.
- Games by `scoring.splits.split_of(gameid)`: train 577, development 206, test 165. Rounds with a speaker message: train 28,639 (far 9,621, split 9,564, close 9,454), development 10,197 (3,418 / 3,404 / 3,375), test 8,158 (2,743 / 2,725 / 2,690). Training rounds the human pair got right: 25,657.
- Training games by `half_of` (below): half A 280 games / 13,910 rounds, half B 297 games / 14,729 rounds.
- CIEDE2000 computed as specified in Task 2 matches the corpus difference columns within 1 unit on about 99.5% of values (not exactly). Classifying each round's triple with it at threshold 20 agrees with the corpus `condition` on 46,941 of 47,041 rounds (99.8%).
- Description = the round's speaker lines joined by one space in `msgTime` order, then normalised (Task 1). No description is empty after normalising. Words per description: median 2, 95th percentile 9.
- Half-A inventory (descriptions used at least T times in half-A training rounds): T=2 742 descriptions (covering 58.8% of development descriptions), T=3 443 (57.1%), T=5 233 (53.6%), T=10 112 (48.7%).
- Of the 742 half-A descriptions at T=2, 39 contain a word that the half-B listener's vocabulary (words used at least twice in half B) does not have; they account for 1.2% of the inventory's uses (0 at T=10). The scoring listener reads those words as unknown: a small handicap the translator carries by design.
- Probes (one uncontrolled run each, not timings): the Task 3 listener trained on half A reached 83.4% true-target accuracy on development (far 93.3%, split 82.3%, close 74.6%); the Task 6 agents with the normalised channel reached 99.4% on development (close 98.7%). With one agent seed, belief matching over the T=2 inventory gave median best-match divergence (real / random-direction / unrelated): far 0.000 / 0.368 / 0.423, split 0.025 / 0.347 / 0.378, close 0.071 / 0.122 / 0.169.

### Decisions (owner, 2026-12-12)

1. One `ScoreRecord` per measure and condition, plus a `MessagesVerdict` file; stage 1 code is not changed.
2. Three agent seeds `(0, 1, 2)`. An item is one held-out round; its score is the mean over the seeds and over the round's contexts. A comparison's `per_seed_scores` are the per-seed MARGINS (translator minus the other, each a mean over items for that seed).
3. Two human listeners on disjoint halves of the training games: the translator's listener on half A (init seed 10), the scoring listener on half B (init seed 20).
4. The inventory is built from half A. Its threshold T is chosen from (2, 3, 5, 10) on development games.
5. Every development choice (T, the decline cut-offs, the direct baseline's neighbour count k) is made with the translator's own half-A listener. The scoring listener is used only to score and for the yardstick gate; nothing is chosen from its output. The direct baseline still draws on ALL human-correct training rounds (both halves).
6. Declining: one cut-off per condition (far, split, close), set on development by Youden's J: real messages against both control kinds pooled (random-direction vectors and unrelated messages, the unrelated ones drawn from rounds of the same condition). Both control kinds' acceptance rates are reported. There is no bare (round-less) mode (owner ruling 2026-12-12, after agy reproduced the measurement): over a fixed bank of 192 contexts, 1,800 development messages could not be told from random-direction vectors (Youden's J 0.000 on the best divergence, at most 0.047 on four other statistics), an all-zero vector matched better (0.311) than real messages (1.043), and the winning descriptions were hedges ("not red not grey" 221 times, "same" 145). So `translate --vector` needs `--round`.
7. "No message at all" scores exactly 1/3 per item on both measures.
8. The speaker's vector is scaled to a fixed length before the channel noise is added.
9. On a control vector, "agree" compares the scoring listener's pick with the agent listener's pick for the REAL message of that round.
10. The human listener is a factored two-tower model: a description vector dotted with a vector per colour.
11. No cross-target measure. The agent listener's own target accuracy on the transfer contexts is reported per condition, with no pass condition.

### Fixed values

All live in one frozen dataclass, `neuralese.messages.settings.Settings`; its defaults are these values, and tests pass a smaller instance.

| Name | Value |
|---|---|
| `agent_seeds` | `(0, 1, 2)` |
| `translator_listener_seed`, `scoring_listener_seed` | `10`, `20` |
| `listener_embed`, `listener_hidden`, `listener_max_words`, `listener_min_count` | `64`, `128`, `20`, `2` |
| `listener_epochs`, `listener_batch`, `listener_lr` | `12`, `64`, `1e-3` |
| `agent_hidden`, `message_width`, `message_norm`, `channel_noise` | `128`, `16`, `4.0`, `0.5` |
| `agent_epochs`, `agent_batch`, `agent_lr` | `10`, `128`, `1e-3` |
| `translate_contexts` (the round's own + generated) | `8` |
| `transfer_contexts` | `8` |
| `close_below`, `min_difference` | `20.0`, `5.0` |
| `same_colour_below` (translate input) | `3.5` |
| `candidate_batch`, `max_candidates` | `256`, `100_000` |
| `probability_floor` | `1e-6` |
| `inventory_grid`, `k_grid` | `(2, 3, 5, 10)`, `(1, 3, 5, 10, 20, 50)` |
| `yardstick` | `0.75` |
| `decline_limit` | `0.5` |

## Review Focus

1. A `translate` round whose colours fit none of far, split and close (for example a target within 10 of both others while those two are 25 apart), or two of whose colours are closer than 3.5 in CIEDE2000 (a repeat, or two greys of saturation 0), or whose lightness is not 50, or a `--vector` given without `--round`: a one-line error naming the reason (the three distances, the repeated colour, the lightness), exit code 2, no traceback. (Task 11)
2. A second `messages score --final`: refused before any computation, with the first final set untouched; a run killed while writing leaves no partial final directory. (Task 10)
3. `score` or `translate` before `train`, or with a stored part made from the other half or seed: stops with the stored-record message naming the field and the command to run. (Tasks 4, 6, 8)
4. A description made only of unknown words, or longer than 20 words: encoded as unknown or cut to 20 words, never a crash or an empty sequence. (Task 3)
5. A failed stop gate (yardstick below 75%, or agents not better than chance in a condition): every later step refuses to run and names the failed gate. (Tasks 4, 6, 8)

## File Structure

```
src/neuralese/messages/__init__.py
src/neuralese/messages/settings.py    Settings (the fixed values above)
src/neuralese/messages/corpus.py      CSV layout check, rounds, descriptions, game halves
src/neuralese/messages/colour.py      HSL -> Lab, CIEDE2000, condition of a triple, colour features
src/neuralese/messages/contexts.py    keyed random generators, generated contexts
src/neuralese/messages/listener.py    vocabulary, human listener, training, beliefs, save/load
src/neuralese/messages/agents.py      speaker, agent listener, training, messages, save/load
src/neuralese/messages/gates.py       yardstick report and agent gate (the two stop points)
src/neuralese/messages/translate.py   inventory, belief matching, decline cut-offs, choice of T
src/neuralese/messages/items.py       the item rules (agree, target) shared by calibration and scoring
src/neuralese/messages/baselines.py   random description, direct, no message, human reference
src/neuralese/messages/score.py       item scores, score records, MessagesVerdict, writing
src/neuralese/messages/commands.py    train / score / translate handlers, artifact paths
src/neuralese/cli.py                  gains the `messages` group
tests/messages_corpus.py              writes a small synthetic corpus CSV for tests
tests/test_messages_<module>.py       one per module above
docs/measurements/2026-12-stage2.md   gate numbers, timings and the development result (Tasks 5, 7, 12)
```

---

### Task 1: Corpus loader and game halves

**Files:**
- Create: `src/neuralese/messages/__init__.py` (docstring only), `src/neuralese/messages/settings.py`, `src/neuralese/messages/corpus.py`, `tests/messages_corpus.py`
- Test: `tests/test_messages_corpus.py`

**Interfaces:**
- Produces:
  - `Settings` (frozen dataclass, fields and defaults exactly as the Fixed values table).
  - `Colour = tuple[int, int, int]` (hue, saturation, lightness in corpus units).
  - `@dataclass(frozen=True) class Round: game: str; number: int; condition: str; colours: tuple[Colour, Colour, Colour]; target: int; clicked: int; human_correct: bool; description: str`. `colours` holds (target, distr1, distr2) reordered by `sorted(range(3), key=lambda i: hashlib.sha256(f"round:{game}:{number}:{i}".encode()).hexdigest())`, never in corpus slot order; `target` and `clicked` (the colour whose columns are `click...`) index into it.
  - `@dataclass(frozen=True) class Corpus: rounds: tuple[Round, ...]; no_message: int` (rounds dropped for having no speaker line).
  - `class CorpusLayoutError(ValueError)`.
  - `normalise(text: str) -> str`: lower-case; every character outside `[a-z0-9']` becomes a space; runs of whitespace collapse to one space; strip.
  - `load_corpus(path: Path) -> Corpus`.
  - `tests/messages_corpus.py` also has `tiny_settings() -> Settings`: `Settings(listener_embed=8, listener_hidden=16, listener_epochs=20, listener_batch=16, listener_lr=0.01, listener_min_count=1, agent_hidden=16, message_width=4, message_norm=2.0, channel_noise=0.2, agent_epochs=20, agent_batch=16, agent_lr=0.01, translate_contexts=3, transfer_contexts=3, inventory_grid=(1, 2), k_grid=(1, 3))` (every other field at its default; three agent seeds stay, since the seed figure refuses fewer). MEASURED in a scratch probe on this corpus recipe with 3 games per part: the tiny listener reached 1.000 on development for init seeds 10, 20 and 0; the tiny agents 0.975 to 1.000 for seeds 0, 1, 2 (0.926 to 1.000 with noise 0.5, hence 0.2). Every test below that trains on the synthetic corpus uses `tiny_settings()`.
  - `half_of(game: str) -> str`: `"A"` if `int(hashlib.sha256(f"1:{game}".encode()).hexdigest(), 16) % 2 == 0` else `"B"`.
  - `build_inventory(rounds: list[Round], threshold: int) -> list[str]`: descriptions used at least `threshold` times in `rounds`, ordered by (-count, description). Every caller passes half-A training rounds.
  - `split_rounds(corpus: Corpus, split: str, *, half: str | None = None) -> list[Round]`: rounds whose `scoring.splits.split_of(round.game)` is `split`; with `half`, only `split == "train"` is allowed (else ValueError) and only games with `half_of(game) == half`.
  - `tests/messages_corpus.py`: `write_corpus(path: Path, *, games_per_part: int = 3, rounds_per_game: int = 30, seed: int = 0) -> Path`, writing all 36 columns in the measured header order: `gameid,clkTime,roundNum,condition,clickStatus,clickColH,clickColS,clickColL,clickLocS,clickLocL,alt1Status,alt1ColH,alt1ColS,alt1ColL,alt1LocS,alt1LocL,alt2Status,alt2ColH,alt2ColS,alt2ColL,alt2LocS,alt2LocL,targetD1Diff,targetD2Diff,D1D2Diff,outcome,msgTime,role,contents,workerid_uniq,numOutcome,numRawWords,numRawChars,numCleanChars,numCleanWords,source` (columns the loader does not read get any plausible value, for example 0 or `human`). Game ids are `g0`, `g1`, ... scanned in order, keeping the first `games_per_part` ids in each of train half A, train half B, development and test (by `split_of` and `half_of`), so every part is populated. Colours: each round draws three distinct buckets b0 (target), b1, b2 from `random.Random(seed).sample(range(6), 3)`; every colour is the bucket centre `(60 * b + 30, 80, 50)`. The target's bucket gives the speaker's word ("red", "yellow", "green", "cyan", "blue", "pink" for buckets 0 to 5), so the word always tells the target apart; round n (1 to `rounds_per_game`) is labelled `("far", "split", "close")[n % 3]`, which need not match `condition_of` (no test relies on that); a second speaker line, where there is one, says "too"; every 10th round has only a listener row; every 7th has two speaker rows; `outcome` is `false` on rounds 5, 15 and 25 (n % 10 == 5: one in each condition, none of them listener-only), and there the click is a distractor (`clickStatus` `distr1`, `alt1Status` `target`, `alt2Status` `distr2`, the order the real corpus uses; on other rounds `target`, `distr1`, `distr2`), otherwise `true` with the click on the target; so with the default 30 rounds every key of the yardstick's `by_condition_and_human_outcome` has rounds.

- [ ] **Step 1: Write the failing tests**

```python
def test_layout_check_names_a_missing_column(tmp_path)        # drop "msgTime" -> CorpusLayoutError mentioning "msgTime"
def test_layout_check_rejects_unknown_role_condition_status(tmp_path)   # each -> CorpusLayoutError naming the value and the row number
def test_layout_check_rejects_out_of_range_colour(tmp_path)   # hue 360 -> CorpusLayoutError
def test_layout_check_rejects_round_fields_that_differ_between_rows(tmp_path)
def test_rounds_without_speaker_are_dropped_and_counted(tmp_path)   # synthetic: corpus.no_message == number of listener-only rounds
def test_several_speaker_lines_join_in_msgTime_order(tmp_path)      # rows written out of time order -> "first second"
def test_normalise():
    assert normalise("  The DARKER-blue one!! ") == "the darker blue one"
    assert normalise("Mint green.") == "mint green"
    assert normalise("it's   teal") == "it's teal"
def test_target_and_clicked_index_into_colours(tmp_path)   # colours[target] is the target's (H,S,L); colours[clicked] the click columns'
def test_colour_order_does_not_follow_corpus_slots(tmp_path)   # over the synthetic rounds, target is not always 0 and clicked is not always 0
def test_write_corpus_populates_every_part(tmp_path)   # games_per_part games in each of train A, train B, development, test
def test_inventory_threshold_and_order()     # descriptions a, a, b, b, b, c with T=2 -> ["b", "a"]
def test_half_of_is_a_fixed_hash():
    assert half_of("1124-1") == ("A" if int(hashlib.sha256(b"1:1124-1").hexdigest(), 16) % 2 == 0 else "B")
def test_split_rounds_half_only_for_train(tmp_path)   # half= with "development" -> ValueError; A and B are disjoint and cover train
def test_real_corpus_counts():   # skips unless ~/.cache/neuralese/filteredCorpus.csv (or $NEURALESE_CACHE) holds the pinned file
    # 46,994 rounds, no_message == 47; development rounds per condition far 3418, split 3404, close 3375;
    # train rounds in half A 13910, half B 14729
```

- [ ] **Step 2: Run them to see them fail** - `uv run pytest -q tests/test_messages_corpus.py`; expect import errors.
- [ ] **Step 3: Implement** `settings.py` and `corpus.py` with the interfaces above. Read with `csv.DictReader(open(path, newline="", encoding="utf-8"))`. `msgTime` is parsed with `float` and must be finite (the corpus writes values like `1459877203862.0`); speaker lines are joined in order of `(float(msgTime), row index)`. `roundNum` is parsed with `int`. The required columns are `gameid, roundNum, condition, role, contents, msgTime, outcome` and, for each of `click`, `alt1`, `alt2`: `Status, ColH, ColS, ColL`. Allowed values: role {speaker, listener}; condition {far, split, close}; the three statuses of a row are exactly {target, distr1, distr2}; outcome {true, false}; H 0..359, S 0..100, L 0..100, all integers. Every error message names the column, the value and the 1-based data row number.
- [ ] **Step 4: Run the tests** - `uv run pytest -q`; expect all pass.
- [ ] **Step 5: Commit** - `git add src/neuralese/messages tests/messages_corpus.py tests/test_messages_corpus.py && git commit -m "feat: colours corpus loader with layout check and game halves"`

### Task 2: Colour maths and contexts

**Files:**
- Create: `src/neuralese/messages/colour.py`, `src/neuralese/messages/contexts.py`
- Test: `tests/test_messages_colour.py`, `tests/test_messages_contexts.py`

**Interfaces:**
- Consumes: `Colour`, `Round`, `Settings` (Task 1).
- Produces:
  - `to_lab(colours: torch.Tensor) -> torch.Tensor` ([..., 3] of H, S, L in corpus units -> [..., 3] Lab, float64). Path: HSL -> sRGB as `colorsys.hls_to_rgb(h/360, l/100, s/100)` does it (write it in torch); sRGB -> linear (`c/12.92` if `c <= 0.04045` else `((c+0.055)/1.055)**2.4`); linear -> XYZ with the sRGB D65 matrix `[[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]`; XYZ -> Lab with white `(0.95047, 1.0, 1.08883)` and the CIE `f` (cube root above `216/24389`, else `(24389/27 * t + 16) / 116`). No rounding to 8-bit values.
  - `ciede2000(lab1: torch.Tensor, lab2: torch.Tensor) -> torch.Tensor` (broadcasting, Sharma, Wu and Dalal 2005, kL = kC = kH = 1).
  - `condition_of(colours: Sequence[Colour], target: int, *, settings: Settings) -> str | None`: with d(target, other1), d(target, other2), d(other1, other2): all three `< close_below` -> "close"; none -> "far"; exactly one target pair `< close_below` and the other two pairs `>=` it -> "split"; otherwise None.
  - `features(colours: torch.Tensor) -> torch.Tensor` ([..., 3] -> [..., 14] float32): `[s/100, l/100]` then, for k = 1, 2, 3 with theta = 2*pi*h/360: `sin(k theta), cos(k theta), s/100 * sin(k theta), s/100 * cos(k theta)`.
  - `@dataclass(frozen=True) class Context: colours: tuple[Colour, Colour, Colour]; target: int`.
  - `key_generator(key: str) -> torch.Generator`: CPU generator seeded with `int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)`.
  - `generate_context(target: Colour, condition: str, generator: torch.Generator, *, settings: Settings) -> Context`: sequential rejection. Candidates are drawn in batches of `candidate_batch` as (randint 0..359, randint 0..99, 50); the first candidate in a batch that qualifies is taken. far: d1 with d(t, d1) >= close_below, then d2 with d(t, d2) >= close_below and d(d1, d2) >= close_below. split: d1 with min_difference <= d(t, d1) < close_below, then d2 with d(t, d2) >= close_below and d(d1, d2) >= close_below. close: d1 with min_difference <= d(t, d1) < close_below, then d2 with both d(t, d2) and d(d1, d2) in [min_difference, close_below). The triple is then put in the order of `torch.randperm(3, generator=generator)`. More than `max_candidates` candidates for one colour raises `ContextError` naming the target and condition.
  - `round_contexts(round: Round, kind: str, *, settings: Settings) -> list[Context]`: `kind="translate"`: the round's own context first, then `translate_contexts - 1` generated from `key_generator(f"translate:{round.game}:{round.number}")`; `kind="transfer"`: `transfer_contexts` generated from `key_generator(f"transfer:{round.game}:{round.number}")`. Anything else: ValueError.
  - `shuffled(context: Context, key: str) -> Context`: the same colours in the order `torch.randperm(3, generator=key_generator(key))`, target index moved with them.

- [ ] **Step 1: Write the failing tests**

```python
# Sharma et al. 2005 test pairs (Lab1, Lab2, expected dE00), tolerance 1e-4:
SHARMA = [((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
          ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
          ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),
          ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644)]
def test_ciede2000_matches_published_pairs()
def test_ciede2000_is_symmetric_and_zero_on_equal_colours()
def test_to_lab_of_grey_has_zero_chroma()           # (h, 0, 50) -> |a| and |b| below 1e-4 for several h (about 1e-5 with these white-point constants, measured)
def test_features_respect_the_hue_circle()          # features of h=0 and h=359 differ by less than features of h=0 and h=180
def test_condition_of_examples()                    # three hand-checked triples, one per condition, and one that is None
def test_condition_of_agrees_with_corpus_labels()   # skips unless the pinned corpus is cached; >= 99.5% of rounds agree
def test_generated_context_has_the_condition()      # for 30 keys x 3 conditions: condition_of(ctx.colours, ctx.target) == condition and min distance >= 5
def test_generated_contexts_are_keyed()             # same key -> identical; different key -> different
def test_round_contexts_translate_starts_with_the_round()
def test_target_position_is_spread()                # over 60 generated contexts every target index 0, 1, 2 occurs
def test_impossible_condition_raises_context_error()   # settings with close_below=0.5, min_difference=0.4, max_candidates=512 -> ContextError
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement** both modules with the interfaces above.
- [ ] **Step 4: Run the tests** - `uv run pytest -q`; expect all pass.
- [ ] **Step 5: Commit** - `feat: CIEDE2000, colour conditions and generated contexts`

### Task 3: Human listener

**Files:**
- Create: `src/neuralese/messages/listener.py`
- Test: `tests/test_messages_listener.py`

**Interfaces:**
- Consumes: `Round`, `Settings`, `features`, `Context` (Tasks 1-2).
- Produces:
  - `@dataclass(frozen=True) class Vocabulary: words: tuple[str, ...]` with `encode(description: str, max_words: int) -> list[int]`: index 0 is padding, 1 is unknown, word i of `words` is i + 2; the first `max_words` words; an empty or all-unknown description encodes as `[1]` (never empty). `Vocabulary.build(descriptions, min_count)`: words used at least `min_count` times, sorted by (-count, word).
  - `class HumanListener(nn.Module)`: text tower `Embedding(len(words)+2, listener_embed, padding_idx=0)` -> `GRU(listener_embed, listener_hidden, batch_first=True)` (packed by length) -> last hidden state -> `Linear(h, h), ReLU, Linear(h, h)`; colour tower `Linear(14, h), ReLU, Linear(h, h)` applied to each colour's features. Methods: `encode_text(descriptions: list[str]) -> Tensor[n, h]`, `encode_colours(colours: Tensor[..., 3]) -> Tensor[..., h]`, `forward(descriptions, colours: Tensor[n, 3, 3]) -> logits Tensor[n, 3]` = dot product of each colour vector with the description vector.
  - `train_listener(rounds: list[Round], *, seed: int, settings: Settings) -> tuple[HumanListener, Vocabulary]`: `torch.manual_seed(seed)` before building the model; vocabulary from these rounds' descriptions; Adam, cross-entropy against `round.target`; each batch's colour order re-permuted per example with a `torch.Generator` seeded with `seed`.
  - `beliefs(listener, text_vectors: Tensor[V, h], colours: Tensor[N, K, 3, 3], *, floor: float) -> Tensor[N, K, V, 3]`: softmax over the three colours of `encode_colours(colours) @ text_vectors.T`, then floored at `floor` and rescaled to sum to 1. Callers chunk N so the result stays below 2 GB.
  - Every inference helper (`beliefs` here, `agent_beliefs`, `agent_picks`, `item_scores`, `translate_vector`, `calibrate`, `score_split`) runs under `torch.inference_mode()`.
  - Every `.pt` and JSON part is written to a temporary file in the same folder and moved into place with `os.replace`, and only then is its `.record.json` written, so a killed run never leaves a truncated part beside a valid record.
  - `save_listener(path: Path, listener, vocabulary, record: StoredRecord)` and `load_listener(path: Path, expected: StoredRecord, *, settings: Settings, remedy: str) -> tuple[HumanListener, Vocabulary]`: `torch.save({"state": state_dict, "words": list(words)}, path)` then `records.write_record`; loading calls `records.check_record` first, then `torch.load(path, weights_only=True)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_vocabulary_unknown_and_truncation():
    v = Vocabulary.build(["red red", "blue"], min_count=2)
    assert v.words == ("red",)
    assert v.encode("zzz qqq", 20) == [1] and v.encode("", 20) == [1]
    assert v.encode(" ".join(["red"] * 30), 20) == [2] * 20
def test_listener_is_permutation_equivariant()      # permuting the 3 colours permutes the logits the same way (atol 1e-6)
def test_listener_ignores_corpus_slot_order()       # trained on synthetic rounds: accuracy on rounds with colours reversed equals accuracy on the original order
def test_listener_learns_the_synthetic_corpus()     # tiny_settings(): development accuracy >= 0.9 (measured 1.000)
def test_training_is_deterministic_for_a_seed()     # two runs, same seed -> identical state dicts; different seed -> different
def test_beliefs_build_no_graph()   # beliefs on a listener in train mode returns a tensor with requires_grad False
def test_beliefs_are_floored_distributions()        # shape [N, K, V, 3], each row sums to 1 within 1e-6, min >= floor / (1 + 3 * floor)
def test_save_and_load_round_trip(tmp_path)         # same logits after load
def test_save_is_atomic(tmp_path, monkeypatch)      # torch.save raising half-way leaves the earlier part and record unchanged and no temporary file
def test_load_with_other_half_names_the_field(tmp_path)   # record saved with inputs train_half "A", expected "B" -> RecordError mentioning "inputs.train_half"
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement** `listener.py` as specified.
- [ ] **Step 4: Run the tests**; expect all pass.
- [ ] **Step 5: Commit** - `feat: factored human listener`

### Task 4: `messages train --step listeners` and the yardstick gate

**Files:**
- Create: `src/neuralese/messages/gates.py`, `src/neuralese/messages/commands.py`
- Modify: `src/neuralese/cli.py` (dispatcher, `cli.py:40-85`), `src/neuralese/records.py:19-20` (add `train_half` to the comment's list of input keys)
- Test: `tests/test_messages_gates.py`, `tests/test_messages_commands.py`, `tests/test_cli.py` (new tests appended)

**Interfaces:**
- Consumes: Tasks 1-3; `fetch.fetch_pinned`, `pins`, `records`, `provenance.code_version`.
- Produces:
  - `cli._build_parser() -> tuple[ArgumentParser, dict[str, ArgumentParser]]`: the second item maps group name (`"stage0"`, `"messages"`) to its sub-parser, so `parser, _ = cli._build_parser()` in the existing tests still works. `main` prints the group's usage when no action is given, and dispatches `stage0` handlers to `neuralese.stage0` and `messages` handlers to `neuralese.messages.commands`, importing each only after parsing.
  - `messages train [--step {listeners,agents,translator,all}] [--artifacts DIR]` (`--step` defaults to `all`, `--artifacts` to `artifacts`); `all` runs the three in order and stops at the first failed gate.
  - `commands.current_settings() -> Settings` (returns `Settings()`; tests monkeypatch it) and `commands.corpus_path() -> Path` (fetches the pinned corpus; tests monkeypatch it).
  - Artifact paths under `DIR/messages/`: `listener-translator.pt`, `listener-scoring.pt`, `agents-seed{s}.pt`, `translator.json`, `gates.json`, `scores/`.
  - Listener records: `StoredRecord(part_type="listener", role="translator's listener", split="train", seed=10, number_format="float32", code_version=code_version(), inputs={"corpus_sha256": pins.CORPUS_SHA256, "train_half": "A"})`; the scoring listener's is the same with `role="scoring listener"`, `seed=20`, `"train_half": "B"`.
  - `gates.yardstick_report(listener, vocabulary, rounds: list[Round], *, inventories: dict[int, set[str]], settings) -> dict` with keys `accuracy` (true target, all rounds), `passed` (`accuracy >= settings.yardstick`), `by_condition` (keys `far`, `split`, `close`) and `by_condition_and_human_outcome` (keys `far/right`, `far/wrong`, `split/right`, `split/wrong`, `close/right`, `close/wrong`; "right" means `human_correct`), `agreement_with_human_clicks` (overall and per condition), `inventory_coverage` (share of these rounds' descriptions in `corpus.build_inventory(half-A training rounds, T)` for each T in `inventory_grid`, keyed by T as a string), `rounds` (count). The `inventories` argument is that mapping, built by the caller.
  - `gates.json` holds `{"yardstick": {"scoring": <report>, "translator": <report of the half-A listener, for information>}, "agents": <the agent_gate result of Task 6>}`; each step rewrites only its own key.
  - A step makes everything downstream of it stale, so before writing anything it first deletes its own key from `gates.json` (a killed run leaves no passed gate over half-written parts), then removes, if present: `listeners` -> `translator.json` (with its `.record.json`) and `scores/development/`; `agents` -> the same; `translator` -> `scores/development/`. `scores/final/` is never removed by any command.
  - Error boundary: `commands.py` catches `RecordError`, `FinalExistsError`, `FetchError`, `CorpusLayoutError` and `ContextError` at the top of each handler, prints the error's message as one line on stderr and returns 3; nothing else is caught. The one exception: `run_translate` catches `ContextError` itself and returns 2 (a user's colours that cannot be given contexts are bad input), before this boundary sees it.
  - Exit codes: 0 done; 3 a gate failed or one of those errors (message: `yardstick failed: the scoring listener picks the target in 71.2% of development rounds (needed 75%). Stop and report to the owner.`); 2 usage.

- [ ] **Step 1: Write the failing tests**

```python
def test_cli_messages_without_action_prints_usage_and_returns_2(capsys)
def test_cli_existing_stage0_parsing_is_unchanged()      # the existing tests in tests/test_cli.py still pass unmodified
def test_cli_messages_train_parses_step_and_artifacts()
def test_yardstick_report_keys_and_pass_rule()           # a fake listener that always picks the target -> accuracy 1.0, passed True; one that never does -> accuracy 0.0, passed False; inventory_coverage hand-checked for two inventories
def test_train_listeners_writes_both_with_records(tmp_path, monkeypatch)   # tiny settings + synthetic corpus: both .pt files, both .record.json, roles and halves as above
def test_train_listeners_trains_on_disjoint_halves(tmp_path, monkeypatch)  # spy on train_listener: the two calls get rounds from half A and half B only, never development or test
def test_retraining_removes_stale_downstream_parts(tmp_path, monkeypatch)   # a translator.json and scores/development/ present before --step listeners are gone after it; scores/final/ is untouched
def test_a_killed_step_leaves_no_passed_gate(tmp_path, monkeypatch)   # make train_listener raise after a passed run: gates.json has no yardstick key; --step agents exits 3
def test_known_errors_are_one_line_exit_3(tmp_path, monkeypatch, capsys)   # corpus_path raising FetchError -> exit 3, one stderr line, no traceback
def test_failed_yardstick_exits_3_and_blocks_later_steps(tmp_path, monkeypatch, capsys)   # settings.yardstick = 1.01 -> exit 3, message names the gate; then --step agents exits 3 naming "yardstick"
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement** the parser change, `gates.yardstick_report`, and `commands.run_train` for the `listeners` step. The yardstick is measured on all development rounds with the scoring listener and the rounds' own colours.
- [ ] **Step 4: Run the tests**; expect all pass, including every existing `tests/test_cli.py` test.
- [ ] **Step 5: Commit** - `feat: messages train trains the two listeners and checks the yardstick`

### Task 5: STOP POINT 1 - the yardstick on the real corpus (TOP-LEVEL ONLY)

Not for a subagent: it takes a timing and decides whether the stage continues.

- [ ] **Step 1:** Check that no other measurement is running: `pgrep -af 'neuralese (messages|stage0) '` prints nothing. First prove the probe can see one: `bash -c 'exec -a "neuralese messages control" sleep 30' &`, run the same `pgrep` as a separate command and see that line (in one command line with the control, `pgrep -f` would also match the shell that holds the control's name), then kill it. Record that background load outside this session (the OS, other users' processes) was not controlled. Run `/usr/bin/time -v uv run neuralese messages train --step listeners` in the background, twice (the second run overwrites the first), with no tool calls while each runs. Record each run's wall time and `Maximum resident set size` from the `time -v` output.
- [ ] **Step 2:** Write `docs/measurements/2026-12-stage2.md`, section "Yardstick": both runs' times as a range; the scoring listener's accuracy overall, per condition and per condition and human outcome; agreement with human clicks; inventory coverage per T; the same for the translator's listener, marked "for information".
- [ ] **Step 3:** If `passed` is false: commit the measurements doc, STOP, and report to the owner (spec: "stop and report before building the translator"). Otherwise commit (`docs: stage 2 yardstick measured`) and continue.

### Task 6: Agents, `messages train --step agents` and the agent gate

**Files:**
- Create: `src/neuralese/messages/agents.py`
- Modify: `src/neuralese/messages/gates.py`, `src/neuralese/messages/commands.py`
- Test: `tests/test_messages_agents.py`, additions to `tests/test_messages_gates.py` and `tests/test_messages_commands.py`

**Interfaces:**
- Consumes: Tasks 1-4; `scoring.compare.compare`.
- Produces:
  - `class Speaker(nn.Module)`: colour encoder `Linear(14, h), ReLU, Linear(h, h)` per colour giving e_j; input `cat(e_target, mean of the two other e_j, mean of all three e_j)`; then `Linear(3h, h), ReLU, Linear(h, message_width)`; output scaled to length `message_norm` (`u / max(|u|, 1e-12) * message_norm`). `forward(colours: Tensor[n, 3, 3], target: Tensor[n]) -> Tensor[n, message_width]`.
  - `class AgentListener(nn.Module)`: colour encoder as above, message encoder `Linear(message_width, h), ReLU, Linear(h, h)`; logits = dot product per colour. `forward(messages: Tensor[n, w], colours: Tensor[n, 3, 3]) -> Tensor[n, 3]`.
  - `train_agents(rounds: list[Round], *, seed: int, settings) -> tuple[Speaker, AgentListener]`: `torch.manual_seed(seed)`; each batch gives the speaker and the listener independently permuted colour orders (a `torch.Generator` seeded with `seed`); Gaussian noise of standard deviation `channel_noise` is added to the messages during training only; Adam, cross-entropy on the listener's pick of the target.
  - `agent_beliefs(listener, messages: Tensor[N, w], colours: Tensor[N, K, 3, 3], *, floor) -> Tensor[N, K, 3]`: softmax over the colours, floored and rescaled like `listener.beliefs`. No noise.
  - `save_agents(path, speaker, listener, record)` / `load_agents(path, expected, *, settings, remedy)`. Record: `StoredRecord(part_type="agents", role="agents", split="train", seed=s, number_format="float32", code_version=..., inputs={"corpus_sha256": pins.CORPUS_SHA256})`.
  - `gates.agent_gate(success: dict[str, list[list[float]]], *, settings) -> dict`: `success[condition][s][i]` is 1.0 when seed s's listener picked round i's target; per condition `compare("chance", "baseline", a=item means over seeds, b=[1/3] * n, per_seed_scores=[mean(seed) - 1/3 for each seed])`; result `{"passed": all three passed, "by_condition": {c: {"success": <mean over items and seeds>, "per_seed": [<mean success of seed 0>, <seed 1>, <seed 2>], "margin": <Comparison.margin>, "seed_figure": <Comparison.seed_figure>, "item_figure": <Comparison.item_figure>, "passed": <Comparison.passed>}}}`.
  - `messages train --step agents` trains seeds 0, 1, 2 on all training rounds (both halves), saves them, measures development success with the speaker and the listener each given the round's colours through `contexts.shuffled(Context(round.colours, round.target), f"speaker:{game}:{number}")` and `f"listener:{game}:{number}"`, writes `gates.json["agents"]`, exits 3 with a message naming the failing condition(s) if not passed. It refuses (exit 3) when `gates.json` has no passed yardstick.

- [ ] **Step 1: Write the failing tests**

```python
def test_message_has_the_fixed_length()             # norm == message_norm within 1e-5 for random inputs
def test_listener_pick_follows_the_colour_when_slots_are_reshuffled()   # spec test: trained tiny agents; reshuffling the listener's slots moves its pick with the target colour in >= 95% of synthetic development rounds
def test_speaker_message_does_not_depend_on_slot_order()   # same colours and target in another order -> same message within 1e-5
def test_agent_beliefs_build_no_graph()   # agent_beliefs on a listener in train mode returns a tensor with requires_grad False
def test_noise_only_in_training()                    # agent_beliefs twice on the same input -> identical
def test_agents_learn_the_synthetic_game()           # tiny_settings(), each of the three seeds: development success >= 0.9 (measured 0.975 to 1.000)
def test_agent_training_is_deterministic_for_a_seed()
def test_agent_gate_passes_and_fails()               # perfect success -> passed; success exactly 1/3 everywhere -> not passed, condition named; per_seed has three values
def test_train_agents_step_needs_a_passed_yardstick(tmp_path, monkeypatch)   # no gates.json -> exit 3 naming "yardstick"
def test_train_agents_writes_three_seeds_with_records(tmp_path, monkeypatch)
def test_load_agents_with_wrong_seed_names_the_field(tmp_path)   # RecordError mentioning "seed"
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement** as specified.
- [ ] **Step 4: Run the tests**; expect all pass.
- [ ] **Step 5: Commit** - `feat: speaker and agent listener with the agent quality gate`

### Task 7: STOP POINT 2 - the agents on the real corpus (TOP-LEVEL ONLY)

- [ ] **Step 1:** Field clear, with its control, as in Task 5. Run `/usr/bin/time -v uv run neuralese messages train --step agents` in the background twice, idle while it runs; record both wall times and maximum resident set sizes.
- [ ] **Step 2:** Add section "Agents" to `docs/measurements/2026-12-stage2.md`: times as a range, development success per condition and per seed, margins and both figures.
- [ ] **Step 3:** If the gate failed in any condition: commit, STOP, report to the owner. Otherwise commit (`docs: stage 2 agents measured`) and continue.

### Task 8: Translator - inventory, belief matching, decline cut-offs, choice of T

**Files:**
- Create: `src/neuralese/messages/translate.py`, `src/neuralese/messages/items.py`
- Modify: `src/neuralese/messages/commands.py`
- Test: `tests/test_messages_translate.py`, `tests/test_messages_items.py`, additions to `tests/test_messages_commands.py`

**Interfaces:**
- Consumes: Tasks 1-6; `scoring.controls.random_direction_like`, `scoring.controls.unrelated`.
- Produces:
  - `@dataclass(frozen=True) class Match: description: str | None; closeness: float; declined: bool` (`description` is None exactly when declined; `closeness` is the best mean divergence either way).
  - `divergence(p_agent: Tensor[N, K, 3], p_human: Tensor[N, K, V, 3]) -> Tensor[N, V]`: mean over K of `sum_c p_agent * (log p_agent - log p_human)` (the spec's KL(agent || human)), computed as `(p_agent * p_agent.log()).sum((1, 2))[:, None] / K - torch.einsum("nkc,nkvc->nv", p_agent, p_human.log()) / K`, never materialising an [N, K, V, 3] product. It is applied in chunks of 256 rows of N.
  - `best_matches(divergences: Tensor[N, V]) -> tuple[Tensor[N], Tensor[N]]` (values, indices; ties go to the lowest index, that is the most common description).
  - `youden_cutoff(real: Tensor, controls: Tensor) -> float`: candidates are the sorted distinct values of both; J(tau) = mean(real <= tau) - mean(controls <= tau); the tau with the largest J, ties to the largest tau, returned as a Python float (callers pass float64 tensors: float32 0.2 is not 0.2). A message is declined when its best divergence is greater than the cut-off.
  - Rule (no public name): for a list of rounds and a kind of contexts, the human beliefs over an inventory are computed once with the translator's listener and reused for every seed and every vector kind (they do not depend on either). How the implementer holds them is their choice; the spy test below pins the rule.
  - `calibrate(dev_rounds: list[Round], agents: dict[int, tuple[Speaker, AgentListener]], listener: HumanListener, vocabulary: Vocabulary, half_a_rounds: list[Round], train_rounds: list[Round], *, settings: Settings) -> dict` (`half_a_rounds` feed the inventory; `train_rounds`, both halves, feed the direct pool in Task 9): for each T in `inventory_grid`: the inventory; per condition the cut-off `youden_cutoff(real, torch.cat([random_direction, unrelated]))` over development best divergences, each pooled over the seeds; the declined share per condition; and the four deciding development scores (transfer agree and transfer target, on split and on close; Task 10 item rules) computed with the TRANSLATOR's listener in place of the scoring listener. T is chosen among those whose declined share is at most `decline_limit` in every condition, by the largest minimum of the four scores, ties to the larger T; if none qualifies, the T with the smallest largest declined share, and `"feasible": false` is recorded. Returns `{"threshold", "inventory", "cutoffs": {"far","split","close"}, "feasible", "table": [one row per T with its scores, declined shares and cut-offs]}`. Control vectors, for agent seed s and condition c over that condition's rounds in corpus order: `random_direction_like(messages, generator=key_generator(f"random-direction:{s}:{c}"))` and `unrelated(messages, generator=key_generator(f"unrelated:{s}:{c}"))`.
  - `items.py` holds the item rules of Task 10 so that `calibrate` (with the translator's listener) and `score` (with the scoring listener) share one implementation: `agent_picks(agent_listener, messages: Tensor[N, w], contexts: list[list[Context]]) -> Tensor[N, K]` and `item_scores(english: list[str | None], agent_pick: Tensor[N, K], contexts: list[list[Context]], listener, vocabulary) -> dict[str, Tensor[N]]` with keys `agree` and `target` (mean over the K contexts; None, a decline, scores 0). `calibrate` has no parameter for the scoring listener: it cannot consult it.
  - `translate_vector(vector: Tensor[w], contexts: list[Context], cutoff: float, agent_listener: AgentListener, listener: HumanListener, vocabulary: Vocabulary, inventory: list[str], *, settings: Settings) -> Match`.
  - `messages train --step translator` (refuses unless both gates in `gates.json` passed) writes `translator.json`, with the calibration result and the direct baseline's k (Task 9), beside `StoredRecord(part_type="translator", role="translator", split="development", seed=None, number_format="float32", code_version=..., inputs={"corpus_sha256": pins.CORPUS_SHA256, "train_half": "A", "listener_sha256": <sha256_file of listener-translator.pt>, "agents_sha256": <the sha256_file values of agents-seed0.pt, agents-seed1.pt and agents-seed2.pt joined by ",">})`. Loaders compute the expected hashes from the files on disk, so a part made from other upstream files fails `check_record` naming the input.

- [ ] **Step 1: Write the failing tests**

```python
def test_item_scores_mean_over_contexts_and_decline_is_zero()   # tests/test_messages_items.py: hand-built picks over K=2 contexts
def test_divergence_is_kl_agent_to_human()   # hand-computed two-context example to 1e-9
def test_best_match_ties_go_to_the_most_common()
def test_youden_cutoff():
    f64 = dict(dtype=torch.float64)
    assert youden_cutoff(torch.tensor([0.1, 0.2], **f64), torch.tensor([0.5, 0.6], **f64)) == 0.2
    # overlapping example worked by hand, and a tie example resolving to the larger tau
def test_declined_exactly_when_closeness_above_cutoff()
def test_human_beliefs_are_computed_once_per_round_and_context()   # spy: listener.encode_colours called once per chunk, not once per seed or vector kind
def test_calibrate_picks_feasible_t_by_minimum_of_four()      # stubbed scores table -> expected T; infeasible table -> smallest worst decline, feasible False
def test_translator_step_needs_both_gates(tmp_path, monkeypatch)
def test_translator_json_has_a_record(tmp_path, monkeypatch)
def test_translator_json_from_another_listener_is_refused(tmp_path, monkeypatch)   # replace listener-translator.pt after the translator step -> loading translator.json raises RecordError naming inputs.listener_sha256
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement** as specified. Chunk rounds (256 at a time) when computing human beliefs; keep peak memory under 2 GB for the T=2 inventory.
- [ ] **Step 4: Run the tests**; expect all pass.
- [ ] **Step 5: Commit** - `feat: belief-matching translator with per-condition decline cut-offs`

### Task 9: Baselines

**Files:**
- Create: `src/neuralese/messages/baselines.py`
- Modify: `src/neuralese/messages/translate.py` (`calibrate` also chooses k), `src/neuralese/messages/commands.py`
- Test: `tests/test_messages_baselines.py`

**Interfaces:**
- Consumes: Tasks 1-8.
- Produces:
  - `random_descriptions(rounds: list[Round], inventory: list[str]) -> list[str]`: for each round, `inventory[torch.randint(len(inventory), (1,), generator=key_generator(f"random:{game}:{number}"))]`; the same for every seed.
  - `@dataclass(frozen=True) class DirectPool: vectors: Tensor[P, w]; descriptions: tuple[str, ...]` built by `direct_pool(train_rounds, speaker) -> DirectPool` from every training round (both halves) with `human_correct`, the speaker given the round's colours in the `speaker:` shuffled order.
  - `direct(pool: DirectPool, queries: Tensor[N, w], k: int) -> list[str]`: cosine similarity; the k most similar pool messages vote; the description with most votes wins; ties go to the tied description whose best neighbour is most similar, then to the alphabetically first.
  - `NO_MESSAGE = 1.0 / 3.0` (the per-item score on both measures).
  - `human_reference(rounds) -> list[str]`: each round's own description (scored with the scoring listener; kind "reference").
  - `calibrate` gains `"direct_k"`: the k in `k_grid` whose four deciding development scores, computed with the translator's listener, have the largest minimum (ties to the smaller k).

- [ ] **Step 1: Write the failing tests**

```python
def test_random_descriptions_are_keyed_and_from_the_inventory()
def test_direct_votes_and_tie_breaks()      # constructed pool: majority wins; 1-1 tie goes to the nearer neighbour's description
def test_direct_pool_uses_only_human_correct_training_rounds()
def test_direct_k_is_chosen_with_the_translator_listener()
def test_calibrate_builds_the_direct_pool_from_both_halves(tmp_path, monkeypatch)   # spy on direct_pool: the rounds it gets include games of half A and half B, and only training games
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement** as specified.
- [ ] **Step 4: Run the tests**; expect all pass.
- [ ] **Step 5: Commit** - `feat: random, direct, no-message and human-reference baselines`

### Task 10: Scoring, the verdict and `messages score`

**Files:**
- Create: `src/neuralese/messages/score.py`
- Modify: `src/neuralese/messages/commands.py`, `src/neuralese/cli.py`
- Test: `tests/test_messages_score.py`, additions to `tests/test_messages_commands.py`

**Interfaces:**
- Consumes: Tasks 1-9 (the item rules below are `items.item_scores` and `items.agent_picks` from Task 8); `scoring.compare.compare`; `scoring.record.make_record, render, to_json, write_final, FinalExistsError`.
- Produces:
  - Item rules, for a held-out round i, seed s, and the English e chosen for some vector (or a decline):
    - the agent's pick per context is `argmax agent_listener_s(m, context)` where m is seed s's REAL message for round i (the speaker given the round's colours in the `speaker:` order, no noise);
    - the scoring listener's pick per context is `argmax scoring_listener(e, context)`;
    - agree = the two picks are equal; target = the scoring pick is the context's target;
    - "in round" uses the round's own colours in the `listener:` order; "transfer" uses `round_contexts(round, "transfer")`; a transfer item value is the mean over its contexts;
    - a declined vector scores 0 on every measure; the item score is the mean over the three seeds.
  - Vectors scored: the real message (translator); `random_direction_like` and `unrelated` controls (made exactly as in Task 8's `calibrate`, keyed by seed and condition), each translated with the round's translate contexts and the condition's cut-off; random description; direct (with the stored k); no message (1/3); human reference.
  - `score_split(split: str, corpus: Corpus, agents: dict[int, tuple[Speaker, AgentListener]], translator_listener: HumanListener, translator_vocabulary: Vocabulary, scoring_listener: HumanListener, scoring_vocabulary: Vocabulary, translator: dict, translator_sha256: str, part_records: dict[str, object], *, settings: Settings) -> tuple[list[ScoreRecord], MessagesVerdict]` (`translator` is the loaded `translator.json` and `translator_sha256` its `provenance.sha256_file`, computed by the caller; `part_records` is the `model` field below; the translator's listener does the belief matching, the scoring listener does all scoring) produces 16 records, `what = f"messages/{place}/{measure}/{condition}"` for place in (in_round, transfer), measure in (agree, target), condition in (far, split, close, all). Each record has comparisons `random`, `direct`, `no_message` (kind baseline), `random_direction`, `unrelated` (kind control), `human` (kind reference), every one with `rule="beats"` and `per_seed_scores` = per-seed margins; `deciding="messages/transfer/agree/split, messages/transfer/agree/close, messages/transfer/target/split, messages/transfer/target/close"`; `parts` (all numbers): `declined_share`, `random_direction_accepted`, `unrelated_accepted`, `agent_in_round_success`, `agent_transfer_target`, `inventory_coverage`, `seed_0`, `seed_1`, `seed_2` (the translator per seed); `model={"agents": [asdict of each seed's record], "translator_listener": ..., "scoring_listener": ..., "translator": ...}`; `data_sha256=pins.CORPUS_SHA256`, `number_format="float32"`, `seeds=(0, 1, 2)`.
  - `@dataclass(frozen=True) class MessagesVerdict: split: str; translator_sha256: str; deciding: tuple[str, ...]; deciding_passed: dict[str, bool]; cells: dict[str, dict[str, object]]; declined_share: dict[str, float] (keys exactly `far`, `split`, `close`; the real messages' declined share, pooled over seeds); decline_limit: float; passed: bool; failures: tuple[str, ...]`. `translator_sha256` is `provenance.sha256_file` of the `translator.json` that was scored. `cells` has one entry per deciding record: `{"translator": float, "best_baseline": str, "best_baseline_value": float, "best_control": str, "best_control_value": float}` (the baseline and the control with the highest `other`), so a reader needs no record file. `passed` is true only when all four deciding records passed and every condition's declined share is at most the limit. `failures` are plain sentences: each failed comparison of a deciding record (`transfer agree on close: not better than direct`), each condition over the decline limit (`declines 61% of real messages on close (limit 50%)`), and, when an `all` record passed while a deciding record failed, `passes on the average of all conditions, which does not count`.
  - `render_verdict(verdict, records) -> str`: `PASS` or `FAIL`, the failures, then `scoring.record.render` of each deciding record. It never prints a translator score without its comparisons.
  - Writing: development results replace `DIR/messages/scores/development/` (each record's `to_json` as `<what with / replaced by _>.json`, plus `verdict.json`). `--final`: if `DIR/messages/scores/final/` exists, raise `FinalExistsError` BEFORE any computation; otherwise write every record with `write_final` and the verdict into a new `DIR/messages/scores/.final.<uuid>.part/` directory, then `os.rename` it to `final/`; an `OSError` with errno `EEXIST` or `ENOTEMPTY` from that rename (another run finished first) is raised as `FinalExistsError`; on any failure the `.part` directory is removed and no `final/` directory is created by this run.
  - `messages score [--final] [--json] [--artifacts DIR]`: refuses (exit 3) unless both gates passed and `translator.json` exists; prints `render_verdict`; with `--json` it prints one JSON object `{"verdict": dataclasses.asdict(verdict), "records": [json.loads(scoring.record.to_json(r)) for r in records]}`. Exit 0 whatever the verdict (a failed verdict is a result).

- [ ] **Step 1: Write the failing tests**

```python
def test_declined_vector_scores_zero_on_every_measure()
def test_control_agree_uses_the_real_message_pick()    # a stub translator returning the same English for real and control -> control agree equals real agree
def test_item_is_mean_over_contexts_and_seeds()        # n_items equals rounds, never rounds x contexts or rounds x seeds
def test_per_seed_scores_are_margins()                 # hand example: seed means (0.8, 0.7, 0.9) vs (0.5, 0.5, 0.6) -> seed figure 0.1
def test_sixteen_records_and_four_deciding()
def test_verdict_needs_split_and_close_each()          # stub records: split and close pass, far fails -> PASS; close fails, all passes -> FAIL with "average" sentence
def test_verdict_fails_on_decline_share_in_any_condition()   # far declined 0.6 -> FAIL naming far
def test_render_never_prints_a_bare_score()            # the output contains each deciding record's full scoring.record.render block, and no line outside those blocks and the verdict.cells lines carries a translator value
def test_final_twice_is_refused_before_computing(tmp_path, monkeypatch)   # second run raises FinalExistsError; a spy shows score_split not called; first files unchanged
def test_final_rename_race_is_final_exists(tmp_path, monkeypatch)   # final/ created (non-empty) between the check and the rename -> FinalExistsError, .part removed
def test_interrupted_final_leaves_no_final_directory(tmp_path, monkeypatch)   # make write_final raise on the third record -> no final/, no .part left
def test_score_builds_the_direct_pool_from_both_halves(tmp_path, monkeypatch)   # same spy as Task 9, through score_split
def test_score_refuses_without_gates_or_translator(tmp_path, monkeypatch)
def test_score_end_to_end_on_the_synthetic_corpus(tmp_path, monkeypatch)   # tiny settings: train --step all then score; exit 0; 16 development JSON files and verdict.json
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement** as specified.
- [ ] **Step 4: Run the tests**; expect all pass.
- [ ] **Step 5: Commit** - `feat: messages score with per-condition records and the verdict`

### Task 11: `messages translate`

**Files:**
- Modify: `src/neuralese/messages/commands.py`, `src/neuralese/cli.py`
- Create: `README.md`
- Test: additions to `tests/test_messages_commands.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: Tasks 1-10.
- Produces: `messages translate --round JSON [--vector JSON] [--seed S] [--json] [--artifacts DIR]`.
  - `--round '{"colours": [[h, s, l], [h, s, l], [h, s, l]], "target": i}'`: exactly these two keys; JSON integers only (a float or a boolean is rejected), H 0..359, S 0..100, L exactly 50 (the only lightness in the corpus; generated distractors are drawn at 50), target 0..2, and every pair of the three colours at least 3.5 apart in CIEDE2000 (owner ruling 2026-12-12; closer colours look the same, so this rejects repeats and two greys of saturation 0 with different hues). MEASURED: `min_difference` (5.0) would have rejected 1,306 of the 47,041 corpus rounds; 3.5 rejects 3 (closest corpus pair 2.98 by the plan's CIEDE2000, 3.53 by agy's implementation). Add `same_colour_below: float = 3.5` to Settings. The condition is `condition_of`; None is an error naming the three distances (exit 2). A `ContextError` while generating contexts is also exit 2 with its message. Seed S (default 0) must be one of `agent_seeds`. The speaker makes the message; the contexts are the given colours plus `translate_contexts - 1` generated from `key_generator("translate:" + json.dumps(round_json, sort_keys=True, separators=(",", ":")))`; the condition's cut-off applies.
  - `--vector '[...]'`: a JSON list of exactly `message_width` finite numbers, booleans rejected (else exit 2 with the reason). Malformed JSON, or a round that is not an object with list-of-three-lists colours, is exit 2 with the parser's reason. Only together with `--round`: the vector replaces the speaker's message for that round, and the contexts and the condition's cut-off are the round's. `--vector` without `--round` is exit 2 with `a vector needs its round: without one, real messages could not be told from random vectors on development`.
  - Output lines: the English (or `nothing readable`), the closeness, the condition, the seed, then the score: in this order: `scores/final/verdict.json` (labelled `test`) if it exists AND its `translator_sha256` equals the current `translator.json`'s; else `scores/development/verdict.json` (labelled `development`) under the same two conditions; otherwise `not yet scored` (with `the stored score is for an earlier translator` when a file was present but did not match). The score shows PASS or FAIL and, for each of the four deciding cells from `verdict.cells`, the translator value with the best baseline's and the best control's name and value beside it. `--json` prints one object: `{"english": str | null, "declined": bool, "closeness": float, "condition": "far" | "split" | "close", "seed": int, "score": null | {"split": "development" | "test", "passed": bool, "cells": <verdict.cells>}}`.

- [ ] **Step 1: Write the failing tests**

```python
def test_translate_round_prints_english_closeness_and_not_yet_scored(tmp_path, monkeypatch, capsys)
def test_translate_vector_needs_a_round(tmp_path, monkeypatch, capsys)   # --vector alone -> exit 2, the message above
def test_translate_vector_with_a_round_uses_the_vector(tmp_path, monkeypatch, capsys)   # spy: the speaker is not called; the given vector is matched in the round's contexts
def test_translate_shows_development_then_final_score(tmp_path, monkeypatch, capsys)   # each line with a translator value also shows the baseline and control values
def test_translate_rejects_a_triple_with_no_condition(tmp_path, monkeypatch, capsys)   # a triple condition_of returns None for -> exit 2, message names the three distances, no traceback
def test_translate_context_error_is_exit_2(tmp_path, monkeypatch, capsys)   # generate_context monkeypatched to raise ContextError -> exit 2, one stderr line
def test_translate_rejects_repeated_colours_and_other_lightness(tmp_path, monkeypatch, capsys)   # [[10,50,50],[10,50,50],[200,50,50]], two greys [[10,0,50],[200,0,50],[120,80,50]], and lightness 40 -> exit 2 each, naming the reason
def test_translate_rejects_bad_vectors_and_rounds(tmp_path, monkeypatch, capsys)        # wrong length, NaN, a boolean in the vector, malformed JSON, hue 400, target 3, a float hue, seed 7 -> exit 2 each
def test_translate_json_has_the_same_fields(tmp_path, monkeypatch, capsys)   # exactly the keys english, declined, closeness, condition, seed, score
def test_translate_ignores_a_score_for_an_earlier_translator(tmp_path, monkeypatch, capsys)   # verdict.json with another translator_sha256 -> not yet scored, says why
def test_translate_skips_a_stale_final_for_a_matching_development_score(tmp_path, monkeypatch, capsys)   # final/verdict.json for an earlier translator + matching development/verdict.json -> shows the development score
def test_translate_before_training_names_the_command(tmp_path, capsys)   # "Run: neuralese messages train"
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement** as specified.
- [ ] **Step 4: Run the tests**; expect all pass.
- [ ] **Step 5: Write `README.md`**: one paragraph on what the project is, the three `neuralese messages` commands with one example each, and a section "Honest limits" holding, word for word, the spec's first and third limits ("A good score means the translator is right about what the tests cover. It does not mean it reads everything the model is thinking." and "The messages half translates agents trained here on a colour game, not production AI systems."); the second limit is about the thoughts half and is added with stage 3.
- [ ] **Step 6: Commit** - `feat: messages translate for a round, with an optional vector; README`

### Task 12: Development run, timings and report (TOP-LEVEL ONLY)

- [ ] **Step 1:** Field clear, with its control, as in Task 5. In the background and idle each time: `/usr/bin/time -v uv run neuralese messages train --step translator`, then `/usr/bin/time -v uv run neuralese messages score --json > artifacts/messages/dev-score.json`, each twice; record the wall times and maximum resident set sizes.
- [ ] **Step 2:** Add sections "Translator" (the chosen T and k, the calibration table, the cut-offs, feasibility) and "Development result" (the verdict, the four deciding records, per-condition parts, both controls' acceptance rates, the agent's own transfer target accuracy, times as ranges, peak memory) to `docs/measurements/2026-12-stage2.md`. Commit `docs: stage 2 development result`.
- [ ] **Step 3:** Report to the owner. `messages score --final` is run only on the owner's word, once.

---

## Hand-off notes

- Decisions 5 and 6 were ruled by the owner on 2026-12-12 after a second agy consult (`.clavity/scratch/neuralese-stage2-plan/agy-decline.md`).
- Stage 1 code is consumed, not changed, except `cli.py` (new group) and the `records.py` comment.

## Stand-downs

Panel review of this plan (2026-12-12): a solo round and three agy rounds (`.clavity/scratch/neuralese-stage2-panel/round1.md` to `round3.md`). Every finding was checked (by reading the plan, spec and code it cited, and by measurement where it made a factual claim about data or numbers: float32 0.2, the 17 GB bank tensor, the `.final.json` suffix, `/usr/bin/time`) and FOLDED: 4 solo, 21 in round 1, 6 in round 2, and in round 3 (verdict CLEAN) three gaps named in its answers. None was discarded below the floor or accepted unverified. Panel verdict: GREEN at 2587b3f. After it: a self-audit (the synthetic corpus recipe and `tiny_settings` measured, a census control, a README step), two agy-first consults with owner rulings (bare mode removed; lightness 50 only), and a minimum colour distance for `--round` (first 5.0, measured to reject 1,306 corpus rounds, then 3.5 by owner ruling); panel round 4 reviewed those edits and found one defect (wrong clicks fell in one condition only), FOLDED with a different fix from the one proposed, which would have left one condition empty; round 5 (verdict CLEAN) checked the fold and counted 24 right and 3 wrong development rounds per condition. Panel verdict: GREEN.
