# Stage 0 count with worked examples, on a rented GPU (2026-12-11)

Status: **the larger model (Qwen 2.5 1.5B) clears the survivor floor when every train and development question is counted; the smaller one does not. The choice of model and the next step are with the owner.** The test questions have not been touched.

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

## Not done

- `THOUGHTS_MODEL`, `THOUGHTS_FORMAT` and `DEV_MODEL` are not pinned.
- The test questions have not been filtered (plan Task 14: `stage0 count --final-test --examples 3`, run once, floor 100).
