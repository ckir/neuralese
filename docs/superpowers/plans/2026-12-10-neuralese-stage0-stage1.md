# Neuralese stage 0 and stage 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the project skeleton, the scoring core every later stage reports through, and the model and question tooling needed to measure which small language model this machine can use; then take those measurements and fix the model.

**Architecture:** One `src/`-layout package, `neuralese`. `neuralese.scoring` is pure Python and PyTorch with no model in it. `neuralese.thoughts` wraps a Hugging Face causal language model behind four functions (load, capture, replace, read out) so nothing else touches model internals. A small `neuralese stage0` command runs the environment check, the measurements and the question count.

**Tech Stack:** Python 3.14 (fall-back 3.12), uv, PyTorch 2.15.0 CPU build, `transformers` 5.27.0, pytest.

**Spec:** `docs/superpowers/specs/2026-12-10-neuralese-translator-design.md` (approved at commit 57f027a). This plan covers its "Stage 0" and "Stage 1" sections only. Stages 2 to 4 get their own plans once this code and these measurements exist.

## Global Constraints

- Runtime libraries: `torch` and `transformers` only, as the design says (no direct `numpy` dependency; use `torch` for arithmetic and random numbers). Dev: `pytest` only. Adding any other library is a design change that goes back to the owner.
- `torch` comes from the CPU index `https://download.pytorch.org/whl/cpu`; `uv.lock` must contain no `nvidia-*` or `cuda-*` package. `uv.lock` is committed.
- Stay under 10 GB resident memory; no step may take more than about an hour on this machine.
- Downloaded data and models are never committed. Data files live in the cache directory (`$NEURALESE_CACHE`, default `~/.cache/neuralese`), models in its `models/` sub-directory, and trained parts in `artifacts/` (git-ignored).
- Every download is pinned and checksummed; a failed download or a mismatch stops with a message and leaves no partial file.
- Unit tests run offline: no network, no real model weights. They use tiny randomly initialised models built from local configs.
- The test split of the questions is set aside. No code path reads it without an explicit `allow_test=True`.
- Timing figures are taken only by the top-level session (never a subagent): field checked clear, run backgrounded, no tool calls until it finishes, two runs, quoted as a range.
- Test command for every task: `uv run pytest -q`. A task is done only when the last line reports passes and no failures or errors, and every test named in that task appears in `uv run pytest -q --collect-only`.
- Work on a new branch `feat/stage0-stage1` created from `design/neuralese-translator`. Commit after every task.

### Pinned inputs (measured 2026-12-10)

| What | Pin |
|---|---|
| Colours corpus | `https://raw.githubusercontent.com/futurulus/coop-nets/667923562bc263f71b81fadb94b1224eef7da3b8/behavioralAnalysis/humanOutput/filteredCorpus.csv`, SHA-256 `5bd3567703b9b8e954112710a53688bd4020dc3413b2149fb067bd8f6b87a508` |
| Two-step questions | TwoHopFact (Yang et al., CC-BY-4.0), `https://huggingface.co/datasets/soheeyang/TwoHopFact/resolve/59a84cd883f71641a03fb6fa50da92a9603e7845/TwoHopFact.csv`, 94,576,306 bytes, SHA-256 `522d3764eba5c297f9fc630073ce5e897eac134e1d04824fed4d5349e605e338` |
| `Qwen/Qwen2.5-1.5B` | revision `8faed761d45a263340a0528343f099c05c9a4323` (class `Qwen2ForCausalLM`) |
| `EleutherAI/pythia-410m` | revision `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` (class `GPTNeoXForCausalLM`) |

Measured shape of TwoHopFact: 45,595 rows, 52 categories each with one wording, 19 first-step relations (`r1.category`), 14,168 distinct middle facts (`e2.wikidata_qid`) of which 9,530 appear in more than one category. In every row the phrase (`r2(r1(e1)).subject`) occurs in the two-step prompt (`r2(r1(e1)).prompt`) and is followed by more words, and the middle fact's name (`e2.value`) does not occur in that prompt. Alias columns hold Python literals such as `(('George Orwell', 'Eric Blair'),)`.

### Library facts read from source (`transformers` v5.27.0, fetched read-only)

- `Qwen2ForCausalLM`: blocks at `.model.layers` (`models/qwen2/modeling_qwen2.py:321`), final norm `.model.norm` (`:324`, applied at `:392`), `.lm_head` (`:410`); a block returns a tensor (`:292`).
- `GPTNeoXForCausalLM`: blocks at `.gpt_neox.layers` (`models/gpt_neox/modeling_gpt_neox.py:300`), final norm `.gpt_neox.final_layer_norm` (`:301`, applied at `:357`), `.lm_head` (`:385`); a block returns a tensor (`:270`).
- `output_hidden_states` is not usable for this work: by default the last returned hidden state is overwritten with the post-norm one (`utils/output_capturing.py:310-321`). Vectors are captured with hooks on the blocks.
- The load argument is `dtype`; `torch_dtype` is deprecated (`modeling_utils.py:1401-1406`).
- The Qwen2 tokenizer has no start token by default (`models/qwen2/tokenization_qwen2.py:46`). Whether the GPTNeoX tokenizer adds one was not read; no code may assume either way (positions come from character offsets).

## Review Focus

1. A download cut off part-way: the next run must find no partial file and download again. (Task 2)
2. A comparison where the translator and the baseline tie on every item: margin 0 and both uncertainty figures 0 must report "not better than", never a pass. (Task 4)
3. Fewer than three seeds given for a part that has randomness: an error, not a silent seed figure of zero. (Task 4)
4. A question whose phrase does not end on a token boundary, or occurs twice: counted in the funnel as a preparation error, never scored on a shifted token and never a crash. (Tasks 10, 11)
5. A process killed for memory in the middle of a phase: the log on disk already names the phase that was running. (Task 12)

## File Structure

```
pyproject.toml, uv.lock, .python-version
src/neuralese/__init__.py
src/neuralese/pins.py            pinned URLs, checksums, model revisions (the table above)
src/neuralese/provenance.py      checksums of files, code version, library versions
src/neuralese/fetch.py           pinned, checksummed downloads into the cache
src/neuralese/records.py         the stored record beside every saved part
src/neuralese/cli.py             the `neuralese` command (only `stage0` for now)
src/neuralese/scoring/compare.py   the two uncertainty figures and the pass rules
src/neuralese/scoring/controls.py  meaningless-vector controls
src/neuralese/scoring/splits.py    three-way split by group
src/neuralese/scoring/record.py    score record, report text, final-once writing
src/neuralese/thoughts/model.py      load, capture, replace, read out, next tokens
src/neuralese/thoughts/questions.py  TwoHopFact loader, splits, pairs
src/neuralese/thoughts/positions.py  phrase-end token position and its check
src/neuralese/thoughts/filters.py    model-dependent filters and the funnel
src/neuralese/stage0.py          environment check, measurements, question count
tests/conftest.py                tiny models and tokenizer fixtures
tests/test_<module>.py           one per module above
docs/measurements/2026-12-stage0.md   the measured results and the model decision
```

---

### Task 1: Project skeleton, pins and provenance

**Files:**
- Create: `pyproject.toml`, `.python-version`, `src/neuralese/__init__.py`, `src/neuralese/pins.py`, `src/neuralese/provenance.py`, `src/neuralese/cli.py`, `tests/test_provenance.py`, `tests/test_pins.py`
- Modify: `.gitignore` (add `artifacts/` if absent)

**Interfaces:**
- Produces: `pins.CORPUS_URL`, `pins.CORPUS_SHA256`, `pins.TWOHOP_URL`, `pins.TWOHOP_SHA256` (strings, exactly as in the table); `pins.MODELS: dict[str, tuple[str, str]]` mapping `"qwen"` and `"pythia"` to `(model_id, revision)`.
- Produces: `provenance.sha256_file(path: Path) -> str`; `provenance.code_version(cwd: Path | None = None) -> str` (short git commit, with `-dirty` appended when the tree has uncommitted changes, `"unknown"` outside a git repository); `provenance.library_versions() -> dict[str, str]` with keys `python`, `torch`, `transformers`.
- Produces: console script `neuralese` -> `neuralese.cli:main(argv: list[str] | None = None) -> int`.

- [ ] **Step 1: Write `pyproject.toml`.** Package `neuralese`, `requires-python = ">=3.12"`, dependencies `torch`, `transformers`; dev group `pytest`; `[project.scripts] neuralese = "neuralese.cli:main"`; pytest `testpaths = ["tests"]`. Route torch to the CPU index:

```toml
[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cpu" }
```

Write `.python-version` containing `3.14`.

- [ ] **Step 2: Install.** Run `uv sync`. Then `grep -ciE "^name = \"(nvidia|cuda)" uv.lock`; expected `0`. Then `uv run python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"`; expected `2.15.0+cpu 5.27.0`. If install or import fails on 3.14, write `3.12` to `.python-version`, re-run, and record the failing output in `docs/measurements/2026-12-stage0.md` under "Python version".

- [ ] **Step 3: Write the failing tests**

```python
# tests/test_pins.py
def test_pins_are_exact():
    assert pins.CORPUS_SHA256 == "5bd3567703b9b8e954112710a53688bd4020dc3413b2149fb067bd8f6b87a508"
    assert pins.TWOHOP_SHA256 == "522d3764eba5c297f9fc630073ce5e897eac134e1d04824fed4d5349e605e338"
    assert "667923562bc263f71b81fadb94b1224eef7da3b8" in pins.CORPUS_URL
    assert "59a84cd883f71641a03fb6fa50da92a9603e7845" in pins.TWOHOP_URL
    assert pins.MODELS == {
        "qwen": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
        "pythia": ("EleutherAI/pythia-410m", "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"),
    }

# tests/test_provenance.py
def test_sha256_file(tmp_path):
    p = tmp_path / "f"; p.write_bytes(b"abc")
    assert provenance.sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

def test_code_version_marks_dirty(tmp_path, monkeypatch):   # init a repo in tmp_path, commit, then touch a tracked file
    ...  # asserts: clean -> 7+ hex chars; modified -> endswith("-dirty"); non-repo dir -> "unknown"

def test_library_versions_keys():
    assert set(provenance.library_versions()) == {"python", "torch", "transformers"}

def test_cli_without_arguments_prints_usage_and_returns_2(capsys):
    assert cli.main([]) == 2
```

`code_version()` takes an optional `cwd: Path | None = None` so the test can point it at `tmp_path`.

- [ ] **Step 4: Run to see them fail.** `uv run pytest -q`; expected: import errors.
- [ ] **Step 5: Implement** `pins.py`, `provenance.py`, and `cli.py` with an `argparse` parser that has one sub-command group, `stage0`, with no actions yet.
- [ ] **Step 6: Run.** `uv run pytest -q`; expected `5 passed`.
- [ ] **Step 7: Commit.** `git add -A pyproject.toml uv.lock .python-version .gitignore src tests && git commit -m "feat: project skeleton, pins and provenance"`

---

### Task 2: Pinned downloads

**Files:** Create `src/neuralese/fetch.py`, `tests/test_fetch.py`

**Interfaces:**
- Consumes: `provenance.sha256_file`.
- Produces: `fetch.cache_dir() -> Path` (`$NEURALESE_CACHE` or `~/.cache/neuralese`, created); `fetch.FetchError(RuntimeError)`; `fetch.fetch_pinned(url: str, sha256: str, name: str, *, opener=urllib.request.urlopen) -> Path`.

Behaviour: if `cache_dir()/name` exists and its checksum matches, return it without touching the network. Otherwise stream to `name + ".part"`, checksum, and rename into place only on a match. On any network error or mismatch, delete the `.part` file and raise `FetchError` whose message contains the URL and, for a mismatch, both `expected <sha>` and `found <sha>`. A cached file with the wrong checksum is treated as absent (re-downloaded), not returned.

- [ ] **Step 1: Write the failing tests** (the `opener` argument is replaced by a fake returning a bytes stream; `NEURALESE_CACHE` is set to `tmp_path`)

```python
def test_returns_cached_file_without_network(...)      # opener raises if called
def test_downloads_and_verifies(...)                   # file lands, checksum equal
def test_mismatch_raises_and_leaves_nothing(...):
    with pytest.raises(fetch.FetchError) as e: ...
    assert "expected" in str(e.value) and "found" in str(e.value)
    assert list(tmp_path.iterdir()) == []
def test_interrupted_download_leaves_nothing_and_retries(...)   # opener's stream raises OSError mid-read; then a good opener succeeds
def test_corrupt_cached_file_is_replaced(...)
```

- [ ] **Step 2: Run to see them fail.** Expected: `AttributeError` or import error.
- [ ] **Step 3: Implement `fetch.py`.**
- [ ] **Step 4: Run.** Expected: every test passes, none fail or error.
- [ ] **Step 5: Commit.** `git commit -am "feat: pinned checksummed downloads"` (after `git add`).

---

### Task 3: Stored records

**Files:** Create `src/neuralese/records.py`, `tests/test_records.py`

**Interfaces:**
- Produces:

```python
@dataclass(frozen=True)
class StoredRecord:
    part_type: str            # e.g. "listener", "lens", "detector", "belief-table"
    role: str                 # e.g. "scoring listener", "translator's listener"
    split: str                # "train" | "development" | "test" | "none"
    seed: int | None
    number_format: str        # "float32" | "bfloat16"
    code_version: str
    inputs: dict[str, str]    # only the keys that apply, from:
                              # base_model, base_revision, corpus_sha256,
                              # questions_sha256, fitting_text_sha256, layer

class RecordError(RuntimeError): ...
def write_record(artifact: Path, record: StoredRecord) -> Path      # writes artifact.name + ".record.json" beside it
def check_record(artifact: Path, expected: StoredRecord, *, remedy: str) -> StoredRecord
```

`check_record` raises `RecordError` when the artifact is missing, the record file is missing, or any field differs. Message forms, exactly:
- `"{artifact} is missing. Run: {remedy}"`
- `"{artifact} has no stored record. Run: {remedy}"`
- `"{artifact}: stored record field '{field}' expected {expected!r}, found {found!r}. Run: {remedy}"` (the first differing field in declaration order; for `inputs`, the field name is `inputs.<key>`).

`code_version` is the one exception (owner's ruling, 2026-12-10): a differing `code_version` does not raise. `check_record` emits `warnings.warn("{artifact}: made by code version {found}, now running {expected}", RecordWarning)` and returns the stored record. Every other field still raises. `class RecordWarning(UserWarning)` is part of this module.

- [ ] **Step 1: Write the failing tests**

```python
def test_round_trip(tmp_path)                       # write then check returns an equal record
def test_missing_artifact_message(tmp_path)         # "is missing. Run: neuralese messages train"
def test_missing_record_message(tmp_path)           # "has no stored record. Run:"
def test_field_mismatch_names_field_and_both_values(tmp_path):
    ...  # seed 1 stored, seed 2 expected
    assert "field 'seed' expected 2, found 1" in str(e.value)
def test_input_mismatch_names_the_key(tmp_path)     # "field 'inputs.corpus_sha256' expected"
def test_role_distinguishes_two_listeners(tmp_path) # same everything, role differs -> RecordError naming 'role'
def test_code_version_mismatch_warns_and_loads(tmp_path):
    with pytest.warns(records.RecordWarning, match="made by code version abc1234, now running def5678"):
        got = check_record(artifact, expected_with_def5678, remedy="x")
    assert got.code_version == "abc1234"
def test_code_version_mismatch_does_not_hide_another_mismatch(tmp_path)   # code version and seed both differ -> RecordError naming 'seed'
```

- [ ] **Step 2: Run to see them fail.**
- [ ] **Step 3: Implement `records.py`** (JSON, sorted keys).
- [ ] **Step 4: Run.** Expected: every test passes, none fail or error.
- [ ] **Step 5: Commit.** `feat: stored records for saved parts`

---

### Task 4: The comparison rule

**Files:** Create `src/neuralese/scoring/__init__.py`, `src/neuralese/scoring/compare.py`, `tests/test_compare.py`

**Interfaces:**
- Produces:

```python
def seed_figure(per_seed_scores: Sequence[float], *, deterministic: bool = False) -> float
def item_figure(a: Sequence[float], b: Sequence[float], *, resamples: int = 2000, seed: int = 0) -> float

@dataclass(frozen=True)
class Comparison:
    name: str                       # e.g. "direct", "random", "control"
    kind: str                       # "baseline" | "control" | "reference" | "earlier-stage"
    translator: float               # mean of a
    other: float                    # mean of b
    margin: float                   # translator - other
    seed_figure: float
    item_figure: float
    rule: str                       # "beats" | "not_worse"
    passed: bool

def compare(name: str, kind: str, a: Sequence[float], b: Sequence[float], *,
            per_seed_scores: Sequence[float] = (), deterministic: bool = False,
            rule: str = "beats", resamples: int = 2000, seed: int = 0) -> Comparison
```

Definitions (decisions the spec leaves to the plan):
- `a` and `b` are per-item scores for the same items in the same order (for a part trained with several seeds, each item's score is its mean over seeds). Unequal lengths or empty input raise `ValueError`.
- `seed_figure` is `max - min` of the per-seed overall scores. With `deterministic=True` it is `0.0` and `per_seed_scores` is ignored. Otherwise fewer than 3 scores raise `ValueError("at least three seeds")`.
- `item_figure` is the half-width of the 95% percentile interval of `mean(a - b)` under a paired bootstrap (resample item indices with replacement, same indices for `a` and `b`), using `torch.Generator().manual_seed(seed)`. Half-width = (97.5th percentile - 2.5th percentile) / 2.
- `rule="beats"`: `passed = margin > max(seed_figure, item_figure)` (strict). `rule="not_worse"`: `passed = margin >= -max(seed_figure, item_figure)`.
- `kind="reference"` comparisons are informational; `compare` still fills `passed`, and Task 7 ignores it for the verdict.

- [ ] **Step 1: Write the failing tests**

```python
def test_seed_figure_is_range():            assert seed_figure([0.70, 0.74, 0.71]) == pytest.approx(0.04)
def test_seed_figure_needs_three():         # pytest.raises(ValueError, match="at least three seeds") for [0.7, 0.8]
def test_seed_figure_deterministic_is_zero(): assert seed_figure([], deterministic=True) == 0.0
def test_item_figure_zero_when_identical(): assert item_figure([1,0,1,1], [1,0,1,1]) == 0.0
def test_item_figure_reproducible():        # same seed -> same value; value > 0 for a = [1]*60+[0]*40, b = [1]*40+[0]*60
def test_item_figure_shrinks_with_more_items()   # 1000 items < 100 items, same rates
def test_all_ties_do_not_pass():
    c = compare("direct", "baseline", [1,0,1], [1,0,1], deterministic=True)
    assert c.margin == 0 and c.passed is False
def test_clear_win_passes():                # a = [1]*90+[0]*10, b = [1]*40+[0]*60, per_seed_scores=[.90,.89,.91] -> passed
def test_win_inside_seed_spread_fails():    # same items, per_seed_scores=[.30,.90,.95] -> passed is False
def test_win_inside_item_figure_fails():    # 20 items, a wins 11, b wins 9, deterministic=True: margin 0.1 > seed figure 0 but < item figure -> passed is False
def test_item_figure_has_the_right_size():  # a = [1]*200+[0]*200, b = [0]*400 shuffled alike: figure within 15% of 1.96*0.5/sqrt(400) = 0.049
def test_not_worse_rule():                  # a slightly below b within the item figure -> passed; far below -> not passed
def test_length_mismatch_raises()
```

- [ ] **Step 2: Run to see them fail.**
- [ ] **Step 3: Implement `compare.py`.**
- [ ] **Step 4: Run.** Expected: every test passes, none fail or error.
- [ ] **Step 5: Commit.** `feat: comparison rule with seed and item figures`

---

### Task 5: Meaningless-vector controls

**Files:** Create `src/neuralese/scoring/controls.py`, `tests/test_controls.py`

**Interfaces:**
- Produces: `random_direction_like(vectors: torch.Tensor, *, generator: torch.Generator) -> torch.Tensor` and `unrelated(vectors: torch.Tensor, *, generator: torch.Generator) -> torch.Tensor`, both taking and returning shape `[n, d]`.

`random_direction_like`: each output row has the same Euclidean length as the matching input row and a direction drawn from a standard normal; a zero row maps to a zero row (no NaN); output dtype equals input dtype (computed in `float32` internally, so `bfloat16` inputs work). `unrelated`: the input rows reordered so that no row stays in its own place (a derangement); `n < 2` raises `ValueError`.

- [ ] **Step 1: Write the failing tests**

```python
def test_random_direction_keeps_length():   # norms equal to 1e-4 relative, n=50, d=64
def test_random_direction_is_not_the_input(): # cosine similarity with input < 0.5 for every row at d=256
def test_zero_row_stays_zero_without_nan()
def test_random_direction_keeps_dtype():    # bfloat16 in -> bfloat16 out
def test_reproducible_with_same_generator_seed()
def test_unrelated_moves_every_row():       # for n in (2, 3, 10): no row equals its original; multiset of rows unchanged
def test_unrelated_uses_the_generator():    # n=10: seeds 0 and 1 give different orders; the same seed gives the same order
def test_unrelated_needs_two()
```

- [ ] **Step 2: Run to see them fail.**
- [ ] **Step 3: Implement `controls.py`.**
- [ ] **Step 4: Run.** Expected: every test passes, none fail or error.
- [ ] **Step 5: Commit.** `feat: meaningless-vector controls`

---

### Task 6: Three-way split by group

**Files:** Create `src/neuralese/scoring/splits.py`, `tests/test_splits.py`

**Interfaces:**
- Produces: `split_of(group: str, *, seed: int = 0) -> str` returning `"train"`, `"development"` or `"test"`; `SPLITS = ("train", "development", "test")`.

Rule: `int(sha256(f"{seed}:{group}").hexdigest(), 16) % 100`; `< 60` train, `< 80` development, otherwise test. A group's split never depends on what other groups exist.

- [ ] **Step 1: Write the failing tests**

```python
def test_stable_values():                   # pin three literal groups to their splits for seed 0 (compute once, paste)
def test_proportions():                     # 10,000 groups "g0".."g9999": train 58-62%, development 18-22%, test 18-22%
def test_seed_changes_assignment():         # at least 30% of 1,000 groups differ between seed 0 and seed 1
```

- [ ] **Step 2: Run to see them fail.**
- [ ] **Step 3: Implement `splits.py`.**
- [ ] **Step 4: Run.** Expected: every test passes, none fail or error.
- [ ] **Step 5: Commit.** `feat: three-way split by group`

---

### Task 7: Score record and report

**Files:** Create `src/neuralese/scoring/record.py`, `tests/test_record.py`

**Interfaces:**
- Consumes: `Comparison` (Task 4), `provenance.code_version`, `provenance.library_versions`.
- Produces:

```python
class BareScoreError(ValueError): ...
class FinalExistsError(RuntimeError): ...

@dataclass(frozen=True)
class ScoreRecord:
    what: str                          # e.g. "messages/transfer/target"
    split: str                         # "development" | "test"
    n_items: int
    translator: float
    comparisons: tuple[Comparison, ...]
    verdict: bool
    deciding: str                      # name of the measure that decides the verdict
    parts: dict[str, float]            # named sub-scores (per condition, halves, rates)
    model: dict[str, object]           # {"id":..., "revision":...} or dataclasses.asdict(StoredRecord)
    data_sha256: str
    number_format: str
    seeds: tuple[int, ...]
    code_version: str
    library_versions: dict[str, str]

def make_record(*, what, split, n_items, translator, comparisons, deciding, parts,
                model, data_sha256, number_format, seeds) -> ScoreRecord
def render(record: ScoreRecord) -> str
def to_json(record: ScoreRecord) -> str
def write_final(record: ScoreRecord, directory: Path) -> Path
```

Rules:
- `make_record` raises `BareScoreError("a translator score is never reported on its own")` unless `comparisons` holds at least one `kind="baseline"` and at least one `kind="control"`. `split` outside the two allowed values raises `ValueError`.
- `verdict` is true only when every comparison of kind `baseline`, `control` or `earlier-stage` passed.
- `render` prints one line for the translator and one per comparison, each with the other score, the margin and both figures; then `PASS` or, for each failed comparison in order, the line `not better than <name>` (`not as good as <name>` for rule `not_worse`); then the provenance fields. It never prints the translator line without the comparison lines.
- `write_final` accepts only `split="test"` (else `ValueError`), writes `directory/<what with "/" -> "_">.final.json`, and raises `FinalExistsError` naming the existing file if it is already there. Development records are not written by this function.

- [ ] **Step 1: Write the failing tests**

```python
def test_refuses_without_control()                  # baseline only -> BareScoreError
def test_refuses_without_baseline()
def test_verdict_needs_every_gate()                 # one failed baseline -> verdict False
def test_reference_does_not_affect_verdict()
def test_failed_earlier_stage_comparison_fails_the_verdict()   # kind="earlier-stage", rule="not_worse", passed False -> verdict False, render has "not as good as"
def test_render_names_the_failed_baseline():        assert "not better than direct" in render(rec)
def test_render_lists_every_comparison_score()      # each comparison's name and other score appear
def test_json_round_trips_all_fields()              # json.loads(to_json(rec)) has every dataclass field, incl. split and deciding
def test_write_final_once(tmp_path)                 # second call raises FinalExistsError
def test_write_final_rejects_development(tmp_path)
```

- [ ] **Step 2: Run to see them fail.**
- [ ] **Step 3: Implement `record.py`.**
- [ ] **Step 4: Run.** Expected: every test passes, none fail or error.
- [ ] **Step 5: Commit.** `feat: score record, report and final-once writing`

---

### Task 8: Model access

**Files:** Create `src/neuralese/thoughts/__init__.py`, `src/neuralese/thoughts/model.py`, `tests/conftest.py`, `tests/test_model.py`

**Interfaces:**
- Consumes: `pins.MODELS` (Task 1), `fetch.cache_dir` (Task 2).
- Produces:

```python
@dataclass
class LoadedModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerFast
    model_id: str
    revision: str
    number_format: str                  # "float32" | "bfloat16"

@dataclass
class Capture:
    input_ids: torch.Tensor             # [seq]
    offsets: list[tuple[int, int]]      # character span of each token in the prompt
    vectors: torch.Tensor               # [n_blocks + 1, seq, d]; index 0 = input to the first block,
                                        # index k = output of block k-1 (before the final norm)
    logits_last: torch.Tensor           # [vocab], the model's own prediction after the prompt

class ModelUnavailable(RuntimeError): ...
def load_model(key: str, number_format: str) -> LoadedModel           # key in pins.MODELS
def n_layers(lm: LoadedModel) -> int                                  # n_blocks + 1
def capture(lm: LoadedModel, prompt: str) -> Capture
def run_replaced(lm: LoadedModel, prompt: str, layer: int, position: int, vector: torch.Tensor) -> torch.Tensor   # logits_last
def read_out(lm: LoadedModel, vector: torch.Tensor) -> torch.Tensor   # final norm then lm_head, [vocab]
def top_next_tokens(lm: LoadedModel, prompts: list[str], *, batch_size: int = 16) -> list[int]

CHECK_PROMPTS = ("The author of Dune was born in", "The capital of France is called")
def self_check(lm: LoadedModel, prompts: tuple[str, str] = CHECK_PROMPTS) -> list[str]
```

`self_check` is the design's end-to-end check. On the first prompt it captures, replaces a middle-layer vector with itself and confirms the prediction is unchanged, replaces the last vector at the last position with the second prompt's and confirms the prediction equals the second prompt's, and reads out the last vector and confirms it matches the model's own prediction. It returns one `"ok: <what was checked>"` line per check and raises `AssertionError` naming the check that failed. The fixture tokenizer's vocabulary must cover `CHECK_PROMPTS`.

Approach: `_blocks(model)` and `_final_norm(model)` return the modules named in "Library facts read from source" for `Qwen2ForCausalLM` and `GPTNeoXForCausalLM`, and raise `NotImplementedError` naming the class for anything else. Capture uses a forward pre-hook on block 0 (its input is layer 0) and forward hooks on every block. `run_replaced` overwrites one position in the same places (pre-hook for layer 0, hook for layer k). Everything runs under `torch.no_grad()` with the model in `eval()`. `load_model` passes `revision=`, `dtype=` and `cache_dir=fetch.cache_dir() / "models"` and sets `tokenizer.padding_side = "left"`, with the pad token set to the end-of-text token when none exists. `top_next_tokens` batches with left padding and an attention mask. Any `OSError` from loading the model or tokenizer (no network, missing files, a licence not accepted) is re-raised as `ModelUnavailable` with the message `"{model_id} at {revision} could not be loaded: {reason}. Check the network; if the model needs a licence, accept it on its Hugging Face page."` An unknown `key` or `number_format` raises `ValueError`.

`tests/conftest.py` provides `tiny_lm`, parametrised over both architectures, built offline: `Qwen2ForCausalLM(Qwen2Config(vocab_size=V, hidden_size=32, num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2, intermediate_size=64))` and `GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=V, hidden_size=32, num_hidden_layers=3, num_attention_heads=2, intermediate_size=64))`, each with `torch.manual_seed(0)`, wrapped in `LoadedModel(..., model_id="tiny", revision="none", number_format="float32")`. The tokenizer is a `PreTrainedTokenizerFast` around a `tokenizers` word-level model with a whitespace pre-tokenizer, an unknown token, an end-of-text token used for padding, and a vocabulary covering the words in the test prompts.

- [ ] **Step 1: Write the failing tests** (each runs for both architectures)

```python
def test_capture_shapes(tiny_lm):
    c = capture(tiny_lm, "The author of Dune was born in")
    assert c.vectors.shape == (4, len(c.input_ids), 32) and n_layers(tiny_lm) == 4
    assert len(c.offsets) == len(c.input_ids)

def test_read_out_of_last_vector_is_the_models_own_prediction(tiny_lm):
    c = capture(tiny_lm, P)
    assert torch.allclose(read_out(tiny_lm, c.vectors[-1, -1]), c.logits_last, atol=1e-5)

def test_replacing_a_vector_with_itself_changes_nothing(tiny_lm):     # every layer, a middle position
    assert torch.allclose(run_replaced(tiny_lm, P, layer, 2, c.vectors[layer, 2]), c.logits_last, atol=1e-5)

def test_replacing_the_last_layer_at_the_end_gives_the_other_prompts_prediction(tiny_lm):
    a, b = capture(tiny_lm, PA), capture(tiny_lm, PB)
    out = run_replaced(tiny_lm, PA, n_layers(tiny_lm) - 1, len(a.input_ids) - 1, b.vectors[-1, -1])
    assert torch.allclose(out, b.logits_last, atol=1e-5)

def test_replacing_the_last_layer_before_the_end_changes_nothing(tiny_lm):
    # the spec's reason the last layer is not a Swapped baseline
    out = run_replaced(tiny_lm, PA, n_layers(tiny_lm) - 1, 1, torch.randn(32))
    assert torch.allclose(out, a.logits_last, atol=1e-5)

def test_replacing_a_middle_layer_changes_the_prediction(tiny_lm):    # layer 1, last position, random vector -> not allclose

def test_batched_next_tokens_match_single(tiny_lm):
    prompts = [P_SHORT, P_LONG, P_MEDIUM]
    assert top_next_tokens(tiny_lm, prompts, batch_size=3) == [int(capture(tiny_lm, p).logits_last.argmax()) for p in prompts]

def test_unknown_architecture_is_named():   # a GPT2LMHeadModel built from config -> NotImplementedError mentioning "GPT2LMHeadModel"
def test_load_failure_is_explained(monkeypatch):   # AutoModelForCausalLM.from_pretrained raises OSError("offline") -> ModelUnavailable, message has the model id, the revision and "accept it on its Hugging Face page"
def test_load_rejects_unknown_key_and_format()
def test_load_uses_the_project_cache(monkeypatch):   # spy on both AutoModelForCausalLM.from_pretrained and AutoTokenizer.from_pretrained: cache_dir == fetch.cache_dir() / "models", revision == the pinned one
def test_self_check_passes_on_tiny_models(tiny_lm):  assert len(self_check(tiny_lm)) == 3 and all(l.startswith("ok:") for l in self_check(tiny_lm))
def test_self_check_names_a_broken_step(tiny_lm, monkeypatch):   # read_out patched to return zeros -> AssertionError mentioning "read out"; separately, run_replaced patched to ignore its vector -> AssertionError mentioning "replace"
```

- [ ] **Step 2: Run to see them fail.**
- [ ] **Step 3: Implement `model.py` and `conftest.py`.** If `test_read_out_of_last_vector...` or `test_batched_next_tokens...` fails for an architecture, the tests are the oracle: read the installed `transformers` source for that class and fix `model.py`; do not loosen the test.
- [ ] **Step 4: Run.** Expected: every test passes, none fail or error.
- [ ] **Step 5: Check against a real model on this Python.** `uv run python -c "from neuralese.thoughts.model import load_model, self_check; print('\n'.join(self_check(load_model('pythia', 'float32'))))"`. Expected: three `ok:` lines. (First run downloads Pythia 410M, about 1 GB.) If it fails only because of the Python version, write `3.12` to `.python-version`, run `uv sync`, re-run the tests and this check, and record the failing output for `docs/measurements/2026-12-stage0.md`. Any other failure: STOP and report it; do not weaken `self_check`.
- [ ] **Step 6: Commit.** `feat: model access (load, capture, replace, read out)`; include `.python-version` and `uv.lock` if they changed.

---

### Task 9: Questions, splits and pairs

**Files:** Create `src/neuralese/thoughts/questions.py`, `tests/test_questions.py`, `tests/data/twohop_sample.csv` (8 hand-written rows with the real column names)

**Interfaces:**
- Consumes: `scoring.splits.split_of`.
- Produces:

```python
@dataclass(frozen=True)
class Question:
    uid: int
    category: str                 # column "category"
    relation: str                 # column "r1.category"
    prompt: str                   # "r2(r1(e1)).prompt"
    step1_prompt: str             # "r1(e1).prompt"
    step2_prompt: str             # "r2(e2).prompt"
    phrase: str                   # "r2(r1(e1)).subject"
    fact: str                     # "e2.value"  (the middle fact)
    fact_id: str                  # "e2.wikidata_qid"
    answer: str                   # "e3.value"
    answer_aliases: tuple[str, ...]   # flattened "e3.aliases", always including answer
    split: str                    # split_of(fact_id, seed=0)
    detector_holdout: bool        # relation in DETECTOR_HOLDOUT_RELATIONS

DETECTOR_HOLDOUT_RELATIONS = frozenset({"person-spouse", "song-singer", "univ-hqcity"})
def load_questions(path: Path, *, allow_test: bool = False) -> list[Question]
def fact_names(q: Question) -> tuple[str, ...]
def make_pairs(questions: list[Question], *, seed: int = 0) -> list[tuple[Question, Question]]
def sample(questions: list[Question], n: int, *, seed: int = 0) -> list[Question]
```

Decisions:
- **Split by middle fact** (`fact_id`), so no middle fact appears in two splits even when it occurs in several categories. Measured on the pinned file with this rule: 26,784 train, 9,518 development and 9,293 test rows. **Detector hold-out by first-step relation**, as a fixed list and not a hash, because a hash over only 19 relations gave one small relation (63 test rows). The three listed relations hold 11,345 of the 45,595 rows. questions whose relation is held out are never used to fit detectors, and detector scores are reported only on test questions with held-out relations (stage 3 uses the flag; this plan only sets it). Together these give stage 3 test questions with unseen facts for every readout and unseen relations and wordings for detectors, without discarding rows.
- `load_questions` with `allow_test=False` returns only train and development questions; with `allow_test=True` it returns only test questions. It never returns a mix.
- Alias columns are parsed with `ast.literal_eval`. A row that fails to parse, or has an empty prompt, phrase, fact or answer, raises `ValueError` naming the `uid`.
- `fact_names`: the full name, plus one short form (its last whitespace-separated word) when the name has more than one word.
- `make_pairs`: within each `(category, split)` group, sort by `uid`, shuffle with `random.Random(seed)`, then repeat: take the first unpaired question and pair it with the earliest later unpaired question whose `fact_id` and `answer` both differ from its own; if there is none, drop it. Each question is used at most once. It pairs whatever list it is given, so callers pass it questions that already survived the filters.
- `sample`: the first `n` of the questions sorted by `uid` and shuffled with `random.Random(seed)`; the same `n` and seed give the same questions whatever the model.

- [ ] **Step 1: Write the sample CSV and the failing tests**

```python
def test_loads_fields(sample_csv)                   # row uid 0: fact "George Orwell", answer "Motihari", phrase "the author of the novel Nineteen Eighty-Four"
def test_default_load_has_no_test_questions(sample_csv):   assert all(q.split != "test" for q in load_questions(sample_csv))
def test_allow_test_returns_only_test(sample_csv)
def test_same_fact_same_split(sample_csv)           # two rows sharing e2.wikidata_qid in different categories share a split
def test_fact_names():                              # "George Orwell" -> ("George Orwell", "Orwell"); "Plato" -> ("Plato",)
def test_aliases_include_answer_and_are_flat()
def test_bad_alias_literal_names_uid(tmp_path)      # ValueError match "uid 3"
def test_pairs_share_category_and_split_and_differ(sample_csv)
def test_pairs_use_each_question_once(sample_csv)
def test_pairing_scans_past_a_clash():      # shuffled order [a, a2 (same fact as a), b]: result pairs a with b, drops a2
def test_holdout_flag_follows_the_fixed_list(sample_csv)   # a "person-spouse" row True, a "novel-author" row False
def test_split_sizes_on_real_file_if_cached():   # skipped unless the pinned CSV is in the cache: default load gives 26,784 train and 9,518 development questions; allow_test=True gives 9,293
def test_sample_is_seeded_and_model_independent()   # same call twice equal; n larger than available returns all
```

- [ ] **Step 2: Run to see them fail.**
- [ ] **Step 3: Implement `questions.py`.**
- [ ] **Step 4: Run.** Expected: every test passes, none fail or error.
- [ ] **Step 5: Commit.** `feat: two-step questions, splits and pairs`

---

### Task 10: Phrase positions

**Files:** Create `src/neuralese/thoughts/positions.py`, `tests/test_positions.py`

**Interfaces:**
- Consumes: `LoadedModel`, `capture` (Task 8).
- Produces: `class PositionError(ValueError)`; `phrase_end(lm: LoadedModel, prompt: str, phrase: str) -> int`; `resolve_position(lm: LoadedModel, prompt: str, *, index: int | None = None, phrase: str | None = None) -> int`.

`phrase_end`: find `phrase` in `prompt` ignoring case. Zero or more than one occurrence raises `PositionError`. Tokenise the prompt as `capture` does and return the index of the token whose character span ends exactly where the phrase ends; if no token ends there, raise `PositionError("no token ends at the end of the phrase")`. If the phrase ends at the end of the prompt, raise `PositionError("phrase must be followed by more words")`. The index counts over the tokenised prompt including any start token. `resolve_position`: with neither argument, the last token; `index` may be negative; an out-of-range index or both arguments given raise `PositionError`.

- [ ] **Step 1: Write the failing tests** (both architectures via `tiny_lm`)

```python
def test_phrase_end_points_at_last_phrase_token(tiny_lm):
    i = phrase_end(tiny_lm, "The author of Dune was born in", "the author of Dune")
    c = capture(tiny_lm, "The author of Dune was born in")
    assert "The author of Dune was born in"[: c.offsets[i][1]].lower().endswith("the author of dune")
def test_phrase_missing_raises(tiny_lm)
def test_phrase_twice_raises(tiny_lm)               # "the city of the city of"
def test_phrase_at_prompt_end_raises(tiny_lm)
def test_phrase_ending_inside_a_token_raises(tiny_lm)   # phrase "the author of Du"
def test_default_is_last_token(tiny_lm)
def test_negative_index(tiny_lm)
def test_out_of_range_and_both_given_raise(tiny_lm)
```

- [ ] **Step 2: Run to see them fail.**
- [ ] **Step 3: Implement `positions.py`.**
- [ ] **Step 4: Run.** Expected: every test passes, none fail or error.
- [ ] **Step 5: Commit.** `feat: phrase positions with a boundary check`

---

### Task 11: Model-dependent filters and the funnel

**Files:** Create `src/neuralese/thoughts/filters.py`, `tests/test_filters.py`

**Interfaces:**
- Consumes: `top_next_tokens`, `LoadedModel` (Task 8); `Question`, `fact_names` (Task 9); `phrase_end`, `PositionError` (Task 10).
- Produces:

```python
COMMON_FIRST_WORDS = frozenset({"the", "a", "an", "new", "saint", "st", "st.", "san", "santa", "los", "las", "la", "le", "el", "de", "of"})

@dataclass
class Funnel:
    start: int
    steps: list[tuple[str, int, list[str]]]     # (filter name, number removed, up to 3 example prompts)
    def remaining(self) -> int
    def render(self) -> str                     # one line per step: "<name>: -<removed> (e.g. ...)" then "remaining: N"

def first_tokens(lm: LoadedModel, names: Iterable[str]) -> set[int]
def filter_questions(lm: LoadedModel, questions: list[Question]) -> tuple[list[Question], Funnel]
def filter_pairs(lm: LoadedModel, pairs: list[tuple[Question, Question]]) -> tuple[list[tuple[Question, Question]], Funnel]
```

Definitions:
- `first_tokens`: for each name, the first token id of the name tokenised with a leading space and without one (no special tokens added).
- **"Answers correctly"** (used by the filter, and by stage 3's "answer moves"): the model's top next token after the prompt is in `first_tokens(answer_aliases)` for the two-step and second-step prompts, and in `first_tokens(fact_names(q))` for the first-step prompt.
- `filter_questions` applies, in this order, each on the survivors of the one before: `fact_in_prompt` (the fact's full name occurs in the prompt, ignoring case); `position` (`phrase_end` raises); `two_step_wrong`; `step1_wrong`; `step2_wrong`. The two-step prompt is run first because it removes the most, so the two single-step prompts run only on its survivors.
- Order of work is always: `filter_questions`, then `make_pairs` on the survivors, then `filter_pairs`. Pairing before filtering would keep a pair only when both happened to survive, squaring the survival rate.
- `filter_pairs` applies, in order: `common_first_word` (either fact's first word, lower-cased, is in `COMMON_FIRST_WORDS`); `same_fact_token` (`first_tokens(fact_names(a))` and `first_tokens(fact_names(b))` intersect); `same_answer_token` (likewise for the answers' aliases).
- **The survivor count** used by every floor is the number of questions in surviving pairs (twice the number of pairs).

- [ ] **Step 1: Write the failing tests.** Add a `spaced_tokenizer_lm` fixture to `tests/conftest.py`: the tiny Qwen2 model with a `PreTrainedTokenizerFast` around a byte-level BPE tokenizer trained in memory (`tokenizers`, vocabulary size 300) on the test prompts. `top_next_tokens` is replaced with `monkeypatch.setattr(filters, "top_next_tokens", fake)`, where `fake` looks each prompt up in a dict of the token the "model" predicts; `tiny_lm` supplies the tokenizer.

```python
def test_first_tokens_cover_both_spacings(spaced_tokenizer_lm):
    # a byte-level tokenizer, where " Orwell" and "Orwell" start with different tokens
    t = spaced_tokenizer_lm.tokenizer
    with_space, without = t(" Orwell", add_special_tokens=False).input_ids[0], t("Orwell", add_special_tokens=False).input_ids[0]
    assert with_space != without and first_tokens(spaced_tokenizer_lm, ["Orwell"]) == {with_space, without}
def test_keeps_a_question_the_model_knows(tiny_lm, monkeypatch)
def test_removes_in_order_and_counts(tiny_lm, monkeypatch):
    # 6 questions: one per removal reason, one survivor
    kept, f = filter_questions(tiny_lm, qs)
    assert [(n, k) for n, k, _ in f.steps] == [("fact_in_prompt", 1), ("position", 1), ("two_step_wrong", 1), ("step1_wrong", 1), ("step2_wrong", 1)]
    assert f.start == 6 and f.remaining() == len(kept) == 1
def test_single_steps_run_only_on_two_step_survivors(tiny_lm, monkeypatch)   # fake records prompts; step prompts of a two-step failure never requested
def test_position_failure_is_counted_not_raised(tiny_lm, monkeypatch)
def test_pair_filters(tiny_lm, monkeypatch)         # one pair per reason plus one survivor; step names and counts in order
def test_funnel_render_has_examples_and_remaining()
```

- [ ] **Step 2: Run to see them fail.**
- [ ] **Step 3: Implement `filters.py`.**
- [ ] **Step 4: Run.** Expected: every test passes, none fail or error.
- [ ] **Step 5: Commit.** `feat: question and pair filters with a funnel`

---

### Task 12: The `stage0` command

**Files:** Create `src/neuralese/stage0.py`, `tests/test_stage0.py`. Modify `src/neuralese/cli.py`.

**Interfaces:**
- Consumes: everything above.
- Produces:

```python
class PhaseLog:                                   # appends JSON lines to a file, flushing and fsyncing each line
    def __init__(self, path: Path): ...
    def phase(self, name: str) -> ContextManager[None]
        # on entry writes {"phase": name, "event": "start", "rss_mb": ...}
        # on exit  writes {"phase": name, "event": "end", "peak_rss_mb": ..., "seconds": ...}

def measure(key: str, number_format: str, prompts: list[str], log: PhaseLog) -> dict
def count(lm: LoadedModel, questions: list[Question], log: PhaseLog, *, seed: int = 0) -> dict   # phases "filter" and "pair"; the command wraps model loading in phase "load"
```

Commands (`measure` and `count` write their JSON result to `--out` and print it):
- `neuralese stage0 check [--model pythia] [--format float32]` loads the model and runs `model.self_check` (Task 8). Prints each `ok:` line; exit code 0, or 1 with the failing check named.
- Every command writes its phase log to the `--out` path with `.phases.jsonl` appended (`x.json` gives `x.json.phases.jsonl`) (for `check`, to `artifacts/stage0-check.phases.jsonl`). `peak_rss_mb` is the process's high-water mark so far, so it never falls from one phase to the next; the phase in which it rises is the one that needed the memory.
- `neuralese stage0 measure --model {qwen,pythia} --format {float32,bfloat16} --out PATH [--prompts 64]` downloads the questions and the model if needed (inside a `download` phase), then times phases `load`, `run` (`top_next_tokens` over the first `--prompts` prompts of `sample(train+development, ...)`, batch size 16), `capture` and `replace` (8 prompts each). Result keys: `model`, `revision`, `number_format`, `load_seconds`, `seconds_per_prompt`, `capture_seconds_per_prompt`, `replace_seconds_per_prompt`, `peak_rss_mb` (per phase), `top_tokens` (the predicted token ids, for comparing formats), `ok`. A failure in any phase is caught, recorded as `"ok": false` with `"error"` and `"failed_phase"`, and exits 1.
- `neuralese stage0 count --model M --format F --sample N --out PATH [--final-test]` filters `sample(questions, N)`, pairs, filters pairs, in the order fixed in Task 11 (filter questions, pair the survivors, filter pairs), inside phases `load`, `filter` and `pair`, and reports `model`, `revision`, `number_format`, `seed`, `sample_size`, `survivors` (questions in surviving pairs), `survival_rate`, both funnels as text and as lists, `seconds`, and `questions_sha256`. Without `--final-test` it uses train and development questions and also reports survivors per split. With `--final-test` it uses the test questions, refuses if `--out` already exists, and takes `N` as the whole test split unless `--sample` is given.

- [ ] **Step 1: Write the failing tests** (no network: `tiny_lm`, the sample CSV, and a monkeypatched `load_model`)

```python
def test_phase_log_writes_start_before_the_work_runs(tmp_path):
    log = PhaseLog(tmp_path / "p.jsonl")
    with pytest.raises(KeyboardInterrupt):
        with log.phase("load"): 
            assert json.loads((tmp_path / "p.jsonl").read_text().splitlines()[-1]) == {"phase": "load", "event": "start", "rss_mb": ANY}
            raise KeyboardInterrupt
def test_phase_log_end_has_peak_and_seconds(tmp_path)
def test_count_filters_before_pairing(tiny_lm, monkeypatch, sample_csv)     # 4 questions in one category, 2 known to the fake model (different facts and answers): a spy on make_pairs sees exactly those 2 questions; survivors == 2
def test_count_result_names_model_revision_format_and_seed(...)
def test_commands_write_a_phase_log_beside_out(tmp_path, ...)
def test_measure_records_failure_phase(monkeypatch, tmp_path)   # load_model raises -> result ok False, failed_phase "load"
def test_count_reports_survivors_as_questions_in_pairs(tiny_lm, monkeypatch, sample_csv)
def test_count_refuses_second_final_test(tmp_path, ...)        # exit code 1, message names the existing file
def test_count_default_never_loads_test_questions(...)         # spy on load_questions: allow_test is False
def test_cli_stage0_check_exit_code(monkeypatch)
```

- [ ] **Step 2: Run to see them fail.**
- [ ] **Step 3: Implement `stage0.py` and wire the three sub-commands into `cli.py`.** Resident memory is read from `/proc/self/status` (`VmRSS`, `VmHWM`).
- [ ] **Step 4: Run.** Expected: every test passes, none fail or error.
- [ ] **Step 5: Commit.** `feat: stage0 check, measure and count commands`

---

### Task 13: Take the stage 0 measurements and fix the model (ORCHESTRATOR ONLY)

This task is run by the top-level session itself. It must not be given to a subagent, because it contains timing measurements. It writes no product code.

**Files:** Create `docs/measurements/2026-12-stage0.md` and the raw JSON files under `docs/measurements/stage0/`. Modify `src/neuralese/pins.py` (add `THOUGHTS_MODEL`, `THOUGHTS_FORMAT`, `DEV_MODEL`), `tests/test_pins.py`.

**Interfaces:**
- Produces: `pins.THOUGHTS_MODEL: str` (a key of `pins.MODELS`), `pins.THOUGHTS_FORMAT: str`, `pins.DEV_MODEL = "pythia"`.

- [ ] **Step 1: Environment check.** `uv run neuralese stage0 check`. Expected: three `ok:` lines, exit code 0. (Task 8 Step 5 already ran the same check and settled the Python version.)
- [ ] **Step 2: Download ahead of timing.** Run `measure` once for each of `qwen` and `pythia` in `float32` and discard the results, so no timed run includes a download.
- [ ] **Step 3: Clear the field.** List processes; kill any earlier `neuralese stage0` run. Prove the check can see a busy process: start `uv run python -c "while True: pass"` in the background, confirm the listing shows it near 100% of a core, kill it.
- [ ] **Step 4: Timed runs.** One script, backgrounded, that runs `measure` for the four combinations (`pythia`/`qwen` x `float32`/`bfloat16`) in sequence, then the same four again, writing `docs/measurements/stage0/measure-<model>-<format>-run<1|2>.json`. Make no tool call until the completion notice arrives. A combination that fails is a result, not a reason to stop the script: the script does not use `set -e`, and records each command's exit code in `docs/measurements/stage0/exit-codes.txt`. A run the system killed leaves no JSON file; its `.phases.jsonl` then shows the phase that was running, and the run counts as failed with that phase as the reason.
- [ ] **Step 5: Choose each model's format.** A format is usable if both of its runs succeeded and peaked at or under 10,000 MB. If both formats are usable, `bfloat16` is chosen only if its `seconds_per_prompt` is lower than `float32`'s in both runs; otherwise `float32`. If only one is usable, that one. If neither is, the model is excluded. If no model is left, STOP and ask the owner, giving the exit codes and phase logs. Record, for information, the share of the 64 prompts on which the two formats' `top_tokens` agree.
- [ ] **Step 6: Size the sample.** For each remaining model, `N = min(number of train+development questions, floor(3000 / (1.5 x seconds_per_prompt)))`, using the slower of the two runs. Use the smaller `N` for both models so they see the same questions.
- [ ] **Step 7: Count.** Clear the field as in Step 3, then run `count` for each remaining model in its chosen format with `--sample N`, backgrounded, no tool calls until done. Save to `docs/measurements/stage0/count-<model>.json`.
- [ ] **Step 8: Decide.** Apply the spec's selection rule: among models inside the memory and time limits, the one with the most survivors.
  - **At least 200 survivors:** set `THOUGHTS_MODEL` and `THOUGHTS_FORMAT`; go on.
  - **Fewer than 200 and `N` was the whole train+development set:** STOP and ask the owner, as the spec says (the gated Gemma model, a different question source, or shipping the messages half with an honest result).
  - **Fewer than 200 and `N` was cut by the time limit:** STOP and ask the owner a different question: at the measured survival rate, reaching 200 would need about `200 / survival_rate` questions and about that many x 1.5 x `seconds_per_prompt` seconds; do they allow a longer run? Do not describe this as "the model does not think in steps".
- [ ] **Step 9: Size the stage 3 scoring run.** From the chosen model's measured times, record in the measurements document how many questions and layers fit 3,000 seconds: Found costs one `capture` per question; Swapped costs three `replace` runs (partner, unrelated question, random direction) per question per layer. Give the largest number of swapped layers (at most 6) that fits when every development survivor is scored, or, if not even one layer fits, the number of questions that fit with 4 layers. These are development-question figures; the stage 3 plan reads them from this document.
- [ ] **Step 10: Write `docs/measurements/2026-12-stage0.md`:** Python version used and why; the timing table with both runs as a range and the statement that background load on the machine was not controlled; chosen formats; `N` and how it was derived; both funnels in full; survivors per split; the decision. If Python 3.12 was used, include the failing output that caused it (from Task 1 Step 2 or Task 8 Step 5). Update `tests/test_pins.py` to pin the three new constants. Run `uv run pytest -q`; expected: every test passes.
- [ ] **Step 11: Commit.** `git add docs/measurements src/neuralese/pins.py tests/test_pins.py && git commit -m "docs: stage 0 measurements and model choice"`

---

### Task 14: Filter the test questions, once (ORCHESTRATOR ONLY)

Runs only after Task 13 has fixed the model. Top-level session only.

**Files:** Create `docs/measurements/stage0/count-test-<model>.json`. Modify `docs/measurements/2026-12-stage0.md`.

- [ ] **Step 1: Size.** The test split is about a fifth of the questions. If filtering all of it would exceed 3,000 seconds at the measured speed, pass `--sample` with the largest number that fits, and record that it was cut.
- [ ] **Step 2: Run.** `uv run neuralese stage0 count --model <THOUGHTS_MODEL> --format <THOUGHTS_FORMAT> --final-test --out docs/measurements/stage0/count-test-<model>.json`, backgrounded. This command refuses to run a second time.
- [ ] **Step 3: Apply the floor.** At least 100 survivors: record the count and funnel in the measurements document. Fewer: STOP and ask the owner, giving the survival rate and whether the sample was cut by time. Nothing is chosen from this result; no translator has been run on these questions.
- [ ] **Step 4: Commit.** `docs: test-question count for the chosen model`

---

## What this plan does not do

- No `messages` or `thoughts` translate or score commands. `--final` and `--json` exist here as `write_final` and `to_json`; the commands that use them arrive with stages 2 and 3.
- No lens fitting, detectors, Found or Swapped scoring (stage 3), and nothing from stages 2 and 4.
- It records the stage 3 scoring-run size in the measurements document but builds no stage 3 scoring.

## Self-audit (run after writing)

- **Spec coverage.** Stage 0: install and end-to-end check (Tasks 1, 8, 12, 13); two libraries only and CPU build (Task 1); both number formats (Task 13); candidate measurements, selection rule and both floors (Tasks 13, 14); test questions set aside (Tasks 9, 12, 14); scoring-run sizing (Task 13 Step 9); funnel and per-phase memory log (Tasks 11, 12); timing discipline (Task 13). Stage 1: score record fields (Task 7); controls (Task 5); no bare score (Task 7); pass rules (Task 4); three-way split (Tasks 6, 9); final-once and JSON (Task 7); pinned revisions and lockfile (Task 1); stored records and stop-with-message (Tasks 3, 8).
- **Decisions this plan makes that the spec left open,** each stated where it is used: TwoHopFact as the question source; split by middle fact with detector hold-out by first-step relation; "answers correctly" as a first-token rule; survivors counted as questions in surviving pairs; the item figure as a half-width; `write_final` refusing a second write; the common-first-word list; one short form per name being its last word; the three relations held out for detectors; models cached under the project cache directory.
- **Settled by the owner (2026-12-10):** a stored record whose code version differs loads with a warning; every other mismatch stops (Task 3). The design document was updated to match.
- **Not verified here:** that `uv`'s index routing in Task 1 Step 1 yields the CPU build (Step 2 checks it); whether `bfloat16` works on this processor (Task 13 measures it); any speed (Task 13 measures it).

## Stand-downs

Review points set aside, each because the plan states the property and the detail is the implementer's:

- DISCARDED-BELOW-FLOOR: ordering of extra keys in a stored record's inputs; an empty alias string; the command-line error when `--sample` is omitted; an optional `--seed` flag on `stage0 count`; whether `PhaseLog` creates its parent directory. Guard: each is covered by the behaviour stated in the owning task's Interfaces block (Tasks 3, 9, 11, 12).
- DISCARDED-BELOW-FLOOR: position ids under left padding. Guard: Task 8's `test_batched_next_tokens_match_single` fails if batching changes any prediction.
- DISCARDED-BELOW-FLOOR: the 1.5 multiplier in the sample-size formula (Task 13 Step 6) is approximate. Guard: the limit it serves is "about an hour", and Step 8 handles a sample that turned out too small.

End of the plan for stage 0 and stage 1.
