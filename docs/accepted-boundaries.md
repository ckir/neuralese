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
- **The start of `make_pairs`' inner loop is not pinned**: starting it earlier cannot change a pairing,
  because the pairing condition is symmetric and an earlier unpaired question already failed against every
  later one. Compensation: that symmetry (`src/neuralese/thoughts/questions.py:133`) and
  `tests/test_questions.py::test_make_pairs_does_not_depend_on_input_order`. Anchor:
  `src/neuralese/thoughts/questions.py:131`.
- **The final-test refusal race in `run_count` is not driven**: if the marker appears between the check and
  its creation, only the message differs. Compensation: the marker is created with mode `"x"`, so the second
  run still stops (`src/neuralese/stage0.py:416`). Anchor: `src/neuralese/stage0.py:418-420`.
