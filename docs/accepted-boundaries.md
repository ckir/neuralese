# Accepted test boundaries

Behaviours the test suite deliberately does not pin through a direct test, each with the compensation that
covers it and a code anchor. A later test audit re-checks that each compensation still exists before honouring
the entry; an entry whose compensation is gone becomes a live gap again. Owner-deferred gaps are not kept here:
they are tracked debt in the anomalies log. Add new entries under a dated heading; remove closed ones.

## 2026-12-12 (test audit of feat/stage0-stage1)

- **The replay test cannot see a change to the text of the worked-example lines.** The recorded run stores
  token ids, not prompts, so `tests/test_replay.py` looks predictions up by the prompt today's code builds.
  Compensation: `tests/test_examples.py::test_trailing_period_is_not_doubled` and the other prefix tests pin
  the line text; rebuilt prefixes reproduced 288 of 288 recorded predictions on CPU
  (`docs/measurements/2026-12-stage0-gpu.md`). Anchor: `src/neuralese/thoughts/examples.py:96`.
- **Dropping `re.escape` in `names_in_text` changes no decision on the real data** (the replay stays green).
  Compensation: `tests/test_names.py::test_names_in_text_needs_a_boundary_on_each_side_and_escapes_the_name`.
  Anchor: `src/neuralese/thoughts/names.py:48`.
- **`add_special_tokens=False` in `first_tokens` is not tested.** Both pinned tokenizers add no token either
  way (measured 2026-12-12: Qwen `[12095]` and Pythia `[7785]` for " Paris" with and without). Compensation:
  the model pins in `src/neuralese/pins.py:17-20`; re-open this entry if a model is added there. Anchor:
  `src/neuralese/thoughts/filters.py:55`.
- **Catching `UnicodeDecodeError` separately in `_read_record` is not observable**: it is a `ValueError`, so the
  caller reports the same error either way. Compensation:
  `tests/test_records.py::test_a_record_file_that_is_not_utf8_stops_with_a_remedy` pins the behaviour.
  Anchor: `src/neuralese/records.py:53`.
- **Starting `make_pairs`' inner loop at 0 instead of `i + 1` is not pinned**: it cannot change a pairing,
  because the pairing condition is symmetric and an earlier unpaired question already failed against every
  later one. (Starting it at `i - 1` does change pairings and is pinned by
  `tests/test_questions.py::test_make_pairs_pairs_each_question_with_the_earliest_later_partner`.)
  Compensation: that symmetry (`src/neuralese/thoughts/questions.py:133`) and
  `tests/test_questions.py::test_make_pairs_does_not_depend_on_input_order`. Anchor:
  `src/neuralese/thoughts/questions.py:131`.
- **Dropping `attention_mask=mask` from the batched forward pass changes no logit** under the pinned
  transformers 5.27 with `use_cache=False` and our `position_ids` (measured 2026-12-12: the mutant matches
  single-prompt `capture` within 1e-7 on both tiny architectures; with the cache on, the same call differs by
  0.2). The likely cause, not yet read in the source, is that transformers splits a batch into packed
  sequences where `position_ids` restart at 0. Compensation: the explicit mask stays, and
  `tests/test_model.py::test_batched_logits_match_single_not_just_the_top_token` catches any change that
  does alter the logits. Re-open on a transformers upgrade. Anchor: `src/neuralese/thoughts/model.py:243`.
- **Dropping `padding_side="left"` from the batched tokenizer call is not observable**: `load_model` sets
  the tokenizer's padding side to left (`src/neuralese/thoughts/model.py:79`), and so does the test
  fixture. Compensation: that line and the batch tests in `tests/test_model.py`. Anchor:
  `src/neuralese/thoughts/model.py:234`.
- **The final-test refusal race in `run_count` is not driven**: if the marker appears between the check and
  its creation, only the message differs. Compensation: the marker is created with mode `"x"`, so the second
  run still stops (`src/neuralese/stage0.py:416`). Anchor: `src/neuralese/stage0.py:418-420`.

## 2026-12-13 (test audit of feat/stage2-messages)

- **The "fewer than two development rounds in a condition" refusal is not driven** in `score_split`,
  `calibrate` or the diagnostics script. The real development split comes only from the checksum-pinned
  corpus (47,041 rounds; `src/neuralese/fetch.py:38-39` returns the cached file only when its SHA-256
  matches, and a download that does not match is refused), so every condition has far more than two rounds.
  Compensation: that pin, and the refusal itself raising a `ValueError` that names the condition and the
  count. Anchors: `src/neuralese/messages/score.py:216`, `src/neuralese/messages/translate.py:303`,
  `docs/measurements/stage2/diagnose.py:164`.
- **`_check_vocabulary` is not driven through `translate_vector`, `calibrate` or `score_split`** (it is
  pinned through `items.py`). Every caller gets its listener and vocabulary as one pair from
  `load_listener`, which builds the listener from that same vocabulary
  (`src/neuralese/messages/listener.py:133-137`), so a mismatched pair cannot reach these paths.
  Compensation: that construction, and the same check in `items.py:78`, pinned by
  `tests/test_messages_items.py:76` (`pytest.raises(ValueError, match="vocabulary")`). Anchor:
  `src/neuralese/messages/translate.py:90`.
