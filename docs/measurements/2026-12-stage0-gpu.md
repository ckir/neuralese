# Stage 0 count with worked examples, on a rented GPU (2026-12-11)

Status: **after the leak fixes, Qwen 2.5 1.5B passes the owner's training and development bar (788 survivors, 324 outside the two largest categories; bar 400 and 160) and is the selected model. The two named categories are `person-birthcity-cntry` and `univ-hqcity-cntry`.** The test questions had not been touched when this was recorded. The first results below, at code version f7ac085, are kept for the record.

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

## Not done

- `THOUGHTS_MODEL`, `THOUGHTS_FORMAT` and `DEV_MODEL` are not pinned.
- The test questions have not been filtered (plan Task 14: `stage0 count --final-test --examples 3`, run once; owner's test bar: at least 100 survivors, at least 40 outside the two named categories).
