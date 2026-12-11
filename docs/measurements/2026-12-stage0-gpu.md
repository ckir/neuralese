# Stage 0 count with worked examples, on a rented GPU (2026-12-11)

Status: **the stage 0 counts are recorded: Qwen 2.5 1.5B (float32) passes the owner's bar on training and development (788 survivors, 324 outside the two named categories; bar 400 and 160) and on test (174 survivors, 88 outside them; bar 100 and 40), and is pinned as `THOUGHTS_MODEL`. The branch review that followed changed the filter and example code (see "After the branch review" below), so these results reproduce only at the code versions they were made with; what to do about that is with the owner.** The two named categories are `person-birthcity-cntry` and `univ-hqcity-cntry`. The first results below, at code version f7ac085, are kept for the record.

## Why this run

The first count (`2026-12-stage0.md`) found no question that either model answers under the bare-prompt rule. The owner ruled (2026-12-11): count again with solved examples placed before each prompt, using one fixed set of three examples per category, a stricter rule for junk names, and 5,000 questions per model, on a rented GPU.

## The rule, as run (code version f7ac085)

- **Examples:** for each category, three training-split questions are chosen as examples, ranked by how rare the first words of their answer and fact are in the category (`examples.category_examples`). Every question of a category sees the same three examples, so both questions of a pair see identical text before their prompts.
- **Exclusions:** a question gets no examples, and is removed as `no_examples`, if it shares its uid, fact, answer, or the first word of its answer or fact with one of its category's examples. That removes 163 of 36,302 questions.
- **Correct answer:** the model's top next token after the prompt must be the first token of an accepted name. With examples, names that are 2 characters or shorter, or that start with a common word ("the US", "St. Louis"), are not accepted, unless no other name is left.
- **Pairs:** pairs are made from the kept questions within each category, then filtered exactly as before. A survivor is a question in a surviving pair.

## Machine

- One rented instance (vast.ai): NVIDIA RTX PRO 5000 Blackwell with 48 GB, 256 CPU cores, 503 GB RAM, Ubuntu 24.04, Python 3.14.10, torch 2.15.0+cu132, transformers 5.27.0.
- The setup and run scripts are `stage0-gpu/box-setup.sh` and `stage0-gpu/box-run.sh`; the other dependencies are pinned from `uv.lock` in `stage0-gpu/box-reqs.txt`.
- The end-to-end check (`stage0 check --device cuda`) passed for both models in both number formats.
- The host is shared hardware and its other load was not controlled. Times below are from single runs and describe that machine only.

## Results (float32, `--examples 3`, seed 0)

| Model | Questions counted | Kept after question filters | Survivors (in pairs) | Floor | Filter time |
|---|---|---|---|---|---|
| Qwen 2.5 1.5B | 5,000 (sample) | 273 | **100** | 200 | 69 s |
| Pythia 410M | 5,000 (sample) | 34 | **14** | 200 | 19 s |
| Qwen 2.5 1.5B | 36,302 (all train + development) | 1,886 | **832** | 200 | 499 s |
| Pythia 410M | 36,302 (all train + development) | 216 | **130** | 200 | 134 s |

- Peak GPU memory (PyTorch allocator, whole process): Qwen about 8.2 GB, Pythia about 2.4 GB.
- Qwen survivors on the full set: 654 train and 178 development. They come from 31 categories and 17 first-step relations, but two categories hold 510 of the 832: `person-birthcity-cntry` with 262 and `univ-hqcity-cntry` with 248.
- 304 of Qwen's survivors fall in the relations held out from detector fitting: `univ-hqcity` 248 and `person-spouse` 56.
- Pythia's survivors come from 8 categories.
- Funnels: the two-step prompt removes most questions (Qwen 29,110 of 36,302; Pythia 32,793), then the first-step prompt (Qwen 4,862; Pythia 3,000).
- Raw results: `stage0-gpu/count-{model}-{5000,36302}.json` with their `.phases.jsonl` logs.
- `stage0-gpu/trial-*-300.json` are a 300-question trial run at code version 15e1e5d, with an earlier ranking of examples; they are kept for the record only.

## Reading

- **The 5,000-question sample is not enough for either model.** The floor is met only by Qwen, and only with every train and development question.
- **The count leans on two kinds of question.** In both, the second step maps a city to its country. Stage 3's controls and per-relation reporting will need to show that results are not carried by these two categories alone.

## After the leak fixes (code version 68cb053)

agy's review of the first results found answers and middle facts named in the prompts themselves. The fixes (commits 4c91581 to 68cb053, reviewed):

- A question is removed when its prompt states the full middle fact (`fact_in_prompt`) or its canonical answer (`answer_in_prompt`, new step).
- A name of the fact or answer that appears in the prompt is no longer accepted as a correct prediction; the question stays if another name is left.
- Single generic words ("University", "City", "Republic" and others) are not accepted names.
- Examples are also excluded when they share a first word with any accepted name of the question.
- The count result now records every prediction made, the surviving pairs, and survivors per category, per relation and per held-out detector relation.

Rerun on all 36,302 training and development questions, float32, `--examples 3`, seed 0, same kind of machine (a new instance; setup `box-setup.sh`, run `box-run2.sh`):

| Model | Kept after question filters | Surviving pairs | Survivors | Train / development | Outside the two largest categories |
|---|---|---|---|---|---|
| Qwen 2.5 1.5B | 1,212 | 394 | **788** | 634 / 154 | **324** |
| Pythia 410M | 184 | 57 | **114** | 96 / 18 | 36 |

- **The bar (owner ruling 2026-12-11): at least 400 survivors, at least 160 outside the two largest categories.** Qwen passes both; Pythia fails both. By the selection rule Qwen is the model.
- **The two named categories, fixed here before any test question is read:** `person-birthcity-cntry` (252 Qwen survivors) and `univ-hqcity-cntry` (212). No tie.
- Qwen survivors come from 31 categories (24 with at least 4) and 17 first-step relations. Held-out detector relations: `univ-hqcity` 212, `person-spouse` 46, `song-singer` 0.
- Qwen question funnel: `no_examples` 344, `fact_in_prompt` 44, `answer_in_prompt` 215, `position` 61, `two_step_wrong` 29,635, `step1_wrong` 4,599, `step2_wrong` 192. Pair funnel: `common_first_word` 6, `same_fact_token` 49, `same_answer_token` 111.
- Raw results: `stage0-gpu/leaks-fixed/count-{qwen,pythia}-36302.json`.

## The test questions, filtered once (code version 57673f5)

Run once on the 9,293 test questions, after the two categories above were committed (c5b556a): `stage0 count --final-test --model qwen --format float32 --device cuda --examples 3` (`box-run-test.sh`). Code version 57673f5 differs from 68cb053 only in documentation. Examples come from training questions only.

| Kept after question filters | Surviving pairs | Survivors | In `person-birthcity-cntry` / `univ-hqcity-cntry` | Outside them |
|---|---|---|---|---|
| 296 | 87 | **174** | 36 / 50 | **88** |

- **The test bar (owner ruling 2026-12-11): at least 100 survivors, at least 40 outside the two named categories.** Both are met. Nothing was chosen from this result.
- 24 categories (14 with at least 4 survivors), 15 first-step relations. Held-out detector relations: `univ-hqcity` 50, `person-spouse` 16, `song-singer` 0.
- Question funnel: `no_examples` 115, `fact_in_prompt` 7, `answer_in_prompt` 54, `position` 18, `two_step_wrong` 7,568, `step1_wrong` 1,162, `step2_wrong` 73. Pair funnel: `common_first_word` 1, `same_fact_token` 26, `same_answer_token` 21.
- The result records every prediction (9,099 questions reached the model), the 87 pairs, and the per-category, per-relation and held-out breakdowns: `stage0-gpu/final-test/final-test-qwen.json`.

## After the branch review (capstone, 2026-12-12)

agy's review of the finished branch (six rounds, `0477521..5b01d6e`) found defects in code that the recorded runs used. Measured on the training and development questions:

- **Position bug (fixed in d16b163).** The search for the end of a phrase lower-cased the prompt, and "İ".lower() is two characters, so every offset after an "İ" moved. 75 questions were removed at `position` that should have reached the model, among them all 62 of `president-cntry-anthem` and `anthem-cntry-president` (an example line contains "İstiklâl Marşı"). The error only removed questions; it never kept a wrong one. The test run's `position` step removed 18; how many of them were this bug is not known, because finding out means reading the test questions again.
- **Examples (fixed in f067f90 and 6a71070).** An example is no longer used for a question when its text contains the question's answer or fact as a later word, and a question with a web address in it is never an example. No recorded survivor had its answer or fact in an example line. But the current code picks different examples than the recorded runs in 12 categories, `person-birthcity-cntry` among them.
- **Two weak spots left for the owner.** 4 of the 788 recorded survivors were accepted on a name that fails the clean rule, because the rule falls back to all names when none passes (" La" for "La Congolaise", " Santa" for "Santa Clara"). 20 of 788 have their answer written in their own step-2 prompt ("Singapore Airlines has its headquarters in the country of" / "Singapore").

What stage 3 must do because of this:

- Rebuild each prompt's prefix from the recorded `example_uids` of the stage 0 result it uses, never by choosing examples again with the current code.
- Recompute each question's accepted names with `filters.accepted_names(question, two_step_prefix)`, the function `filter_questions` itself uses (the result records only the predictions). Since the owner's ruling of 2026-12-12 an answer counts only through a clean name: no fallback to all aliases. Drop every recorded pair in which either question has no accepted answer or fact name, and report how many. On the training and development survivors this drops 4 pairs (La Congolaise, La Concorde and both Santa Clara questions, with their partners): 788 → 780 survivors, 324 → 316 outside the two named categories. How many test pairs it drops is known only once stage 3 reads the test questions. After the drop stage 3 checks the test floors again (at least 100 survivors, 40 outside the two categories) and stops and asks the owner if they fail.
- Report the 20 training and development survivors whose answer is written in their own step-2 prompt separately (owner ruling 2026-12-12: a diagnostic, not a filter).
- Treat the recorded results as reproducible only at code version 68cb053 (training and development) and 57673f5 (test).

Checks of that, on this machine's CPU (Qwen, float32, code 764c6cb):

- **Rebuilding from `example_uids` reproduces the recorded answers.** 96 survivors drawn at random (seed 0) from `pair_uids`, all three prompts each, prefixes built from the recorded `example_uids`, batched 16 at a time: the top next token matched the recorded GPU prediction in **288 of 288** prompts. An earlier check that let the current code choose the examples matched 45 of 48 two-step prompts.
- **Building the prefixes is cheap.** `build_prefixes` over all 36,302 training and development questions took 17.8 s and 17.1 s in two runs (other load on the machine not controlled).

## Not done

- The stage 3 run size (plan Task 13 Step 9) was worked out from the CPU timings in `2026-12-stage0.md`; on a GPU it needs measuring again when stage 3 is planned.
- `song-singer`, one of the three relations held out from detector fitting, has no survivors in any split, so stage 3's detector test rests on `univ-hqcity` and `person-spouse`.
