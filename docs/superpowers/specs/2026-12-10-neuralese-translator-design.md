# Neuralese-to-English translator: design

Date: 2026-12-10. Status: approved by the owner on 2026-12-10. Stages 0 and 1 are built; see "Owner rulings after stage 0" for what happens next.

## Intent

A Python program that translates "neuralese" into English, as well as it can be done on the owner's
machine. The prompt was Microsoft's December 2026 warning that AI models are starting to reason and to
talk to each other in vectors of numbers that people cannot read.

Neuralese is not a language with words or grammar. It is the numbers a model uses internally or sends to
another model, and they mean something different in every model. So "translating" means: take such a
vector, produce an English statement about what it carries, and prove the statement is right.

The owner chose to cover both kinds:

- **Thoughts**: the internal vectors of an open language model while it works on a prompt.
- **Messages**: the vectors two trained agents send each other to solve a task together.

## Goals

1. Translate agent messages into English that a human-language listener can act on as well as the
   receiving agent acts on the original vector.
2. Translate a language model's internal vectors into English statements about what the model is holding
   at that point.
3. Score every translation against ground truth that does not come from the translator, and show that
   score next to the scores of trivial baselines and of a meaningless-vector control.
4. Say "nothing readable here" when the evidence does not beat the control.

## Non-goals

- Closed models (OpenAI's Astra and the like). They do not expose their vectors.
- Translating everything a model thinks. The thoughts translator covers what its tests can check; the
  design says so in its output.
- Training large models or anything needing a graphics card.
- Vectors passed between two large language models. There is nothing public to test against.
- One shared `translate(vector)` interface for both kinds. They need different context (a model, prompt,
  layer and position versus a game, speaker and listener) and share only the score report and the
  command-line shell.

## Anti-goals (these make it a failure even if it runs)

- Fluent English that has not been scored.
- A score reported without the baseline and control scores beside it.
- A scoring listener or scoring data that the translator was trained on or tuned against.
- A result that cannot be reproduced because the model version, number format or seed was not recorded.

## Constraints

Measured on 2026-12-10:

- Virtual server, 8 AMD EPYC cores with AVX2 (no AVX-512), 23 GB memory, no swap, no graphics card,
  147 GB disk free.
- Python 3.14.4 and uv 0.12.21 are installed; Python 3.12 and 3.13 are also available through uv.
- `uv pip compile` resolves `torch` 2.15.0, `transformers` 5.27.0, `transformer-lens` 4.4.0,
  `sae-lens` 6.56.17 and `tuned-lens` 0.2.0 on Python 3.14. Resolution only; nothing was installed.
  (Of these the design uses only the first two; see stage 0.)
- Candidate models on Hugging Face: `Qwen/Qwen2.5-1.5B` (1.54 billion parameters, open),
  `EleutherAI/pythia-410m` (open), `google/gemma-2-2b` (2.61 billion,
  needs the owner to accept a licence on the site).
- Human colour descriptions: the Stanford "Colors in Context" corpus (Monroe et al. 2017), 948 games and
  53,365 speaker utterances over 47,041 rounds, one CSV of 9.8 MB. Fetched from
  `https://raw.githubusercontent.com/futurulus/coop-nets/667923562bc263f71b81fadb94b1224eef7da3b8/behavioralAnalysis/humanOutput/filteredCorpus.csv`
  (pinned to that commit), SHA-256
  `5bd3567703b9b8e954112710a53688bd4020dc3413b2149fb067bd8f6b87a508`. The real human listeners picked
  the target in 90.0% of rounds (measured from the file's `outcome` column).
  Measured layout of the file: a `role` column with the values `speaker` and `listener`; the target is
  the colour whose `...Status` column says `target`, and the `click...` columns hold what the listener
  picked (right or wrong); lightness is always 50 and hue runs 0 to 359; 47 rounds have no speaker
  message and 4,833 have several; the two players saw the colours in different slot orders in 83% of
  rows.
  The hosting repository declares no licence, so the file is downloaded at first use into a cache
  directory, checked against that checksum, and never committed to this repository. A failed download or
  a checksum mismatch stops the program with a message; it never continues on partial data.

Not measured, and therefore decided by measurement in stage 0: how fast each candidate model runs here,
how much memory it takes, and whether it can answer two-step questions at all.

Working limits (the designer's call, not measured and not the owner's words; see "Calls made by the
designer"): stay under 10 GB of resident memory; no step in the default workflow may take more than
about an hour on this machine.

## Approaches

Three were considered. A second opinion was taken from the agy peer before choosing; its claims were
checked before use.

| | Build order | How the thoughts translator makes English | Trade-off |
|---|---|---|---|
| A | Thoughts, then messages | The model describes its own vectors in free text | Most readable soonest; nothing stops fluent invention |
| B | Scoring, then messages, then thoughts | Fixed sentences filled from measured readouts | Cannot invent; reads like a lab report |
| C | Same as B | Same as B, then free text as a later stage kept only where it scores as well | B plus a route to readable English; one more stage |

**The owner picked C.** The designer's reasons for recommending it: the peer showed that the first-draft
scoring could be passed by a translator that reads only the model's last layer and reports the next
word, so scoring with controls has to exist first; the messages translator is expected to train quickly
on this machine (not yet measured) and proves the scoring before the harder half; free text is worth
having but must earn its place.

For the messages game, the English could come from an invented mini-grammar or from descriptions written
by people. **The owner picked human-written.** The designer's reason for recommending it: an invented
grammar can be passed by a lookup table, which is decoding and not translation.

## Design

One package, `neuralese`, one command, two independent halves that share a score report.

```
neuralese messages train        train the agents and the human-language models
neuralese messages translate    vector (or a game round) in, English out, with its score context
neuralese messages score        full held-out evaluation with baselines and controls
neuralese thoughts translate    prompt in, per-layer English statements out
neuralese thoughts score        full evaluation with baselines and controls
```

### Stage 0: environment gate and measurements

- Create the project with uv on Python 3.14 and actually install it. Run a short end-to-end check that
  exercises every call the later stages rely on: load the small model, run it once, capture the internal
  vectors, replace one and run again. If anything fails there, pin Python 3.12 and record why.
- Libraries: PyTorch and `transformers` only. The specialist interpretability libraries are not used;
  the per-layer correction is fitted here with plain PyTorch, and no ready-made lens files are
  downloaded. Adding any other library later is a design change that comes back to the owner.
- Measure each candidate in both 32-bit (`float32`) and 16-bit (`bfloat16`) number formats and fix the
  format per model from those numbers. If `bfloat16` fails or is slower than `float32` on this
  processor, `float32` is used. The chosen format is recorded in every result and never changed
  mid-project. The small networks of the messages half always use `float32`.
- Measure, for `Qwen/Qwen2.5-1.5B` and `EleutherAI/pythia-410m`: load time, resident memory, seconds per
  forward pass, and how many two-step questions (stage 3) survive every stage 3 filter. Stage 0 uses
  only the training and development questions; the test questions are set aside first and not touched.
- Selection rule: among models that stay inside the memory and time limits, take the one that leaves
  the most surviving two-step questions. If none leaves at least 400 across training and development
  after all filters, with at least 160 of them outside the two largest categories, stop and ask the owner
  (owner ruling 2026-12-11). Those two categories are the two with the most training and development
  survivors (ties broken alphabetically); they are named in the stage 0 record before any test question
  is read, and stay fixed for the rest of the project; the ways forward then (the gated Gemma model, a different question source, or shipping the messages half with
  an honest "this model does not think in steps" result) are theirs to choose.
- Only after the model is fixed are the test questions put through the same filters. Filtering runs the
  model on a question to see whether it knows the answers; it reads nothing from the translator, and no
  choice is made from the result. If fewer than 100 test questions survive, or fewer than 40
  outside the two categories named above, stop and ask the owner.
- Pick the thoughts model from those numbers. Default expectation is Qwen 2.5 1.5B with Pythia 410M as
  the fast development model. Gemma 2 2B is considered only if both fall short, and then the owner is
  asked first because it needs their licence acceptance. In 32-bit format its weights alone are about
  10.4 GB (2.61 billion parameters at 4 bytes), over the memory limit, so it could only run in 16-bit.
- Measure how long one full scoring run would take and set the number of questions scored and the
  number of swapped layers (stage 3) to fit the time limit, using development questions only. If fewer
  questions are scored than survive, they are picked at random with a recorded seed. The sizes used are
  recorded with the results.
- Every count is printed as a funnel: questions in, and how many each filter removed, with a few
  examples of each kind of removal. Peak memory is logged per phase (load, run, capture, fit), so a
  process the system kills for memory leaves a trail showing where.
- Timing figures are taken by the top-level session with the machine otherwise idle, twice, and quoted as
  a range.

### Stage 1: scoring core

Shared by both halves.

- A score record that always carries: what was translated, the translator's score, each baseline's score,
  the control's score, the number of items, which split they came from (development or test), the pass
  verdict with the two uncertainty figures behind it, the model identifier and revision (or, for models
  trained here, their stored record), the checksum of the data used, number format, seeds, code version
  and library versions. Scores that come per condition or in several parts are carried as named parts
  of the record, with the one that decides the verdict named.
- The meaningless-vector control: vectors with the same length as real ones but random direction, and
  real vectors taken from an unrelated input. A translator must do clearly worse on these than on real
  vectors; the gap is part of the headline score.
- A report that refuses to print a translator score on its own.
- **What counts as passing.** Every comparison uses two uncertainty figures. The seed figure is the gap
  between the best and worst of at least three training seeds; it is zero for parts with nothing random in them. The item figure
  is the 95% interval of the difference, from resampling the scored items in pairs. To pass, a
  translator's margin over each baseline and over the control must exceed the larger of the two. Stage
  4 is held to a different bar against stage 3: it must not be worse by more than the larger of the two.
  Otherwise the report says "not better than <baseline>" in plain words. A failed pass is a reported
  result, not something to tune away on the test items.
- **Three-way data split everywhere:** train, development and test. Every choice (layer, threshold,
  inventory size, sentence pattern) is made on development data. Test items are scored once per reported
  result. The `score` commands run on development data unless given `--final`, which scores the test
  split and writes the record that counts. Both accept `--json`.
- Every downloaded model is pinned to a revision; `uv.lock` is committed.
- Every saved model, fitted part and cached table is stored with a small record of what made it: what
  kind of part it is and its role (for example "scoring listener" as against "translator's listener"),
  which data split it was fitted on, seed, number format, code version, and the identity of each input
  it depends on (base model and revision, corpus checksum, question-set checksum, fitting-text
  checksum, layer), leaving out the ones that do not apply. A mismatch message names the field and
  shows expected against found. Loading one whose record is missing or does not
  match stops with a message that says what to run. The one exception, by the owner's ruling: a record
  that differs only in code version loads with a warning, since otherwise every commit would invalidate
  every trained model. So does a missing model, a failed model download or
  a model that needs a licence the owner has not accepted.

### Stage 2: messages

The game: the Colors in Context reference game. Three colours are shown; the speaker knows which is the
target; the listener must pick it.

- **Agents.** A speaker network turns the three colours and the target into a continuous message vector;
  a listener network takes the vector and the three colours and picks one. They are trained together on
  colour triples drawn from the corpus, with noise on the channel so the code stays smooth. The channel
  is trained end to end. Hue is a circle (0 and 359 are neighbours) and must be fed in a form that
  respects that. The speaker and the listener each get the three colours in their own independently
  shuffled order, in training and in scoring, as the human players did; otherwise the agents can pass
  the game by signalling "slot 2" and carry no colour information. A test checks that the listener's
  pick follows the colour when the slots are reshuffled.
- **Human-language model**, trained only on the corpus's human rounds and frozen before any translator
  work: a model listener (which colour people pick for a description). No model of the human speaker is
  needed: the inventory and the direct baseline take people's wording straight from the corpus. The
  loader checks the file's layout before use and stops if it differs. The model listener
  learns the true target; its agreement with what people actually clicked is measured separately.
  Rounds with no speaker message are dropped and counted, everywhere: in training, in the direct
  baseline and in scoring.
- **Translation by belief matching**, the 2017 method (Andreas, Dragan, Klein, "Translating Neuralese"):
  an agent message and an English description mean the same if they lead a listener to the same belief
  about which colour is meant. For a message, search an inventory of descriptions people actually used
  and return the one whose induced belief is closest to the message's. Closeness is the paper's measure
  averaged over a set of contexts: the Kullback-Leibler divergence KL(agent || human), that is the sum
  over the three colours of p_agent x log(p_agent / p_human), where p_agent is the agent listener's
  belief given the message and p_human is the model human listener's belief given the description.
  Probabilities get a small floor and are then rescaled to sum to one.
- **Which contexts.** When a round is given, the set is that round's three colours plus generated
  contexts: the same target with distractor colours drawn at random so that they match the round's
  difficulty condition. For a bare vector there is no round, so one fixed bank mixing all three
  conditions is used; the output is labelled context-free and carries the note that this mode is not
  separately scored. Generated contexts come from fixed seeds, and the human listener's beliefs over the
  fixed bank are computed once and reused.
- **Inventory.** Descriptions that occur at least a small number of times in the training games.
- **Scoring**, on games held out from everything above:
  - a model listener given only the English picks the same colour the agent listener picks from the
    vector (top pick agreement), and picks the true target;
  - the same two measures on transfer contexts: the same target with distractors generated from a
    different seed, so none were used when choosing the translation. **The transfer measures decide the
    verdict**: both must pass. This is what shows the English carries what the message says about the
    colour, not just "pick that one" in a single round. The in-round measures are reported beside them;
  - a declined message counts as a miss in every measure, since the baselines never decline;
  - the scoring listener is a separately trained copy (different seed and data split) from the one the
    translator uses, and nothing updates it afterwards;
  - beside it: a random description; the "direct" baseline (run the speaker on each training round the
    human pair got right, pair its message with what the human speaker said in that round, and for a new
    message return the most common description among its nearest training messages; the neighbour count
    is set on development games); no message at all; the meaningless-vector control; and as an upper
    reference the model listener given the real human description;
  - the model listener's agreement with the real human listeners' recorded picks is reported, since it is
    a check on the yardstick. The gate itself is on the true target: if the scoring listener picks the
    true target from real human descriptions in fewer than 75% of development rounds (people manage
    90%), the yardstick is too weak: stop and report before building the translator. The 75% figure is
    the designer's provisional call. The report breaks this down by condition and by whether the human
    pair got the round right, and gives the share of held-out descriptions that are in the inventory.
- **Saying "nothing readable".** Belief matching always returns its nearest description, so the
  translator also needs a way to decline. It declines when the best match is no closer than the matches
  control vectors get; the cut-off is set on development games. The share of declined messages is
  reported per condition, and a translator that declines more than half the real messages in any one
  condition fails.
- **Agent quality gate.** Game success and every translation score are reported separately for the
  corpus's three difficulty conditions (far, split, close), so a code that only carries the rough hue
  shows up as a failure on the close condition instead of hiding in the average. The pass rule must
  hold on the split and close conditions each on their own; a pass on the average alone is reported as
  a fail.
- **Split by game**, not by round, so no speaker's wording appears on both sides. Several speaker
  messages in one round are joined into one description; listener chat lines are not used.
- **Stop conditions.** If the agents do not reach a clearly-better-than-chance success rate at the game
  (chance is 33%) in each of the three conditions, or the yardstick fails as above, stop and report to
  the owner instead of continuing.
- **Inputs and outputs.** `messages translate` takes a game round as JSON (three colours, each as hue,
  saturation and lightness in the corpus's units, and the position of the target counted from 0) and
  runs the speaker itself, or a raw vector as a JSON list. It uses the first trained seed unless told
  which with `--seed`. It prints the English, the closeness of the match,
  and the held-out score of the translator that produced it, or "not yet scored" if `messages score`
  has not been run for it. `--json` gives the same as JSON. Trained
  models are saved under an `artifacts/` directory that is not committed.

### Stage 3: thoughts, fixed sentences

**Status (owner ruling 2026-12-14): closed, negative.** A training-only pilot on Qwen2.5-1.5B found no passing
combination of the two untrained word readouts (raw, category-centred), layer and swap method; the fitted correction
and the detectors were not tested (`docs/measurements/2026-12-stage3.md`); the section below is the design as
approved and was not built. See "Owner rulings after stage 0".

- **Unit.** One vector: the model's running internal state at one layer and one token position.
  `neuralese thoughts translate` takes a prompt and a position (default: the last token) and prints one
  statement per layer. The position is a token index counted from 0 over the prompt as the model's
  tokeniser splits it, including any start token it adds (negative counts from the end), or with
  `--phrase` a phrase from the prompt, meaning that phrase's last token. A phrase that occurs more than
  once, or not at all, is an error.
- **Readouts**, none of which generate text:
  - which words the vector already points to, by passing it through the model's own output step
    (its final normalisation and then its word-scoring layer, exactly as the model applies them);
  - the same with a small correction fitted per layer on this machine (a linear map trained so the
    corrected reading matches the model's own final prediction), which reads middle layers better;
  - trained detectors for specific held facts (for example, which entity from a known set).
- **Output.** Fixed sentence patterns filled from those readouts with their strength over the control,
  for example: `Layer 14: holding "Orwell" (41%, control 2%)`. A layer prints up to three words: the
  top-ranked ones whose probability clears the control level. If none does it prints
  `Layer 3: nothing readable`.
- **Test set.** Two-step questions with a known hidden middle fact ("The author of 1984 was born in":
  the middle fact is Orwell). Every question is worded so that the phrase describing the middle fact is
  followed by more words; the two positions below are then never the same token. Only questions the model answers correctly, whose two single steps
  it also answers correctly, are kept. Questions where the middle fact appears in the prompt are
  excluded. The set comes in pairs that differ in the middle fact.
- **Where it looks.** Found is computed at every layer in one run per question, at two positions: the
  last token of the phrase that describes the middle fact ("the author of 1984") and the last token of
  the prompt. Swapped costs one extra run per layer, so it is run on a handful of layers chosen from the
  development Found results, plus the input layer as a baseline. (The last layer is a baseline for
  Found only: a vector replaced there at a position before the end of the prompt cannot reach the
  answer, so swapping it shows nothing.)
- **The headline comes from the middle-fact position only**, at a layer chosen on development questions
  and reported on test questions. At the end of the prompt a late layer already holds the final answer,
  and a detector could work the middle fact out backwards from it; results there are reported but
  cannot be the headline. Any layer and position where the same readout already names the final answer
  is marked and cannot be the headline either.
- **Position check.** Before any scoring, each question's positions are verified: the token chosen as
  the end of the phrase must decode to the end of that phrase. A question that fails is reported as a
  preparation error and never scored on a shifted token.
- **Scoring**, three parts, all reported with baselines:
  - **Swapped** (the headline): move the vector from question B into question A. The statement should
    now name B's middle fact, and the model's answer should move to B's answer. Counted only when both
    happen; the two halves are also reported separately. The same is done with the vector from an
    unrelated question C and with a random-direction vector of the same length, neither of which should
    produce B's fact or B's answer; the headline is the swapped rate minus the higher of those two
    control rates. How often each kind of vector simply breaks the model's answer is reported too. The model's answer "moves to B's answer" when the first token of B's answer
    becomes its top prediction. Misses are broken down: the model kept A's answer, gave B's answer
    in another spelling, or gave something else. Swapping every position of the phrase at once is an
    optional extra measure for pairs whose phrases have the same number of tokens, never at the input
    layer; it is reported under its own name, takes no part in the verdict, and is run only if the
    stage 0 time budget has room.
  - **Found** (supporting): how often the statement names the true middle fact, minus the same on
    control vectors.
  - **Baselines shown beside it**: reading only the last layer, copying a word from the prompt, and the
    same readout applied at the input layer before the model has done any work. If the input layer
    scores as well as the chosen layer, the readout is looking the fact up from the prompt, not reading
    the model's thinking, and the result is reported as a fail.
- **What "names the fact" means.** One rule for `translate` and for scoring. For the word readouts, the
  first token of the fact's name is one of the words the layer would print (up to three top-ranked words
  out of the model's whole vocabulary that clear the control level), and the first token of the pair
  partner's fact does not rank above it. The strength shown is the word's probability; the rate for the
  single top-ranked word is reported too. Names are limited to the full name and
  one short form, each tried with and without a leading space. Pairs whose two facts start with the
  same token, or with a common word such as "The" or "New", are left out, and so are pairs whose two
  final answers start with the same token. For detectors, the choice is among a fixed list of candidates, and
  the report states the list size and the chance rate.
- **What "move the vector" means.** The whole vector at one layer and one position in question A is
  replaced by the vector from the same layer and the matching position in question B. Positions are
  matched by role (end of the middle-fact phrase, or end of the prompt), not by index, since the two
  questions can differ in length.
- **Fitting data.** The per-layer correction is fitted on ordinary text unrelated to the test questions.
  Detectors are fitted on training questions only.
- **Detectors must not do the thinking themselves.** They are kept to the simplest kind (a single linear
  map), and their test questions use question wordings and relations not seen when fitting them.
- **Stop condition.** The stage 0 floors apply (400 across training and development with 160 outside the
  two named categories; 100 in test with 40 outside them). Below them, stop and report to the owner: the
  model does not think in steps often enough to test.
- **Concentration (owner ruling 2026-12-11).** The Swapped headline passes only if it passes both on all
  test questions and on the test questions outside the two categories named in stage 0, at the same
  development-chosen layer; passing on all questions but not without the two is a fail. Every result is
  also reported per category and per first-step relation, with no pass condition attached. Detector
  results on the held-out relations are reported per relation.
- **Outputs.** `thoughts translate` prints one line per layer; `--json` gives the readouts, strengths and
  control values as JSON.
- **Build notes carried from earlier stages (2026-12-13 triage).** These are facts the stage 3 builder must
  handle; none is a design change.
  - Since the capstone fixes f067f90 and 6a71070, `category_examples` (`src/neuralese/thoughts/examples.py:54`)
    picks different worked examples than the recorded stage 0 runs did, in 12 categories (among them
    person-birthcity-cntry). Rebuild each prefix from the `example_uids` recorded in that run's stage 0 JSON;
    never call `category_examples` again for a recorded run.
  - `examples.py` has no public way to build prefixes from recorded uids: there is only `build_prefixes`,
    which chooses its own examples, and `_line` is private. Stage 3 needs something like
    `prefixes_from_uids(example_uids, pool)` sharing `_line`, followed by
    `filters.accepted_names(q, prefix.two_step)`, dropping and counting pairs with an empty fact or answer name.
  - In the pinned `TwoHopFact.csv` (sha 522d3764...), rows uid 129434, 129435 and 130667 carry the truncated
    answer and first alias "National anthem of" (the real alias is "Nasyid al-Yaman al-wathani"), so each
    answer matches its own prompt. Count and report them if they reach a survivor set; do not repair the file.
  - On the GPU machine, run `tests/test_controls.py` before any scoring. Its two CUDA-only tests
    (`test_unrelated_with_a_cuda_generator`, `test_a_cuda_generator_with_vectors_on_the_cpu_gives_a_cpu_result`)
    are skipped on the CPU-only development machine, and they are the only tests that can catch a broken
    device move in `random_direction_like` and `unrelated` (`src/neuralese/scoring/controls.py:13,28`;
    eight mutants that behave identically on the CPU).

### Stage 4: thoughts, readable English (conditional)

**Status (2026-12-14, the controller's call): not run**, because it is conditional on stage 3, which closed negative.

- Add readouts that let the model put its own vector into words: first a single-word fill-in, then short
  free text.
- The single-word fill-in is scored by the stage 3 word rule. For free text, "names the fact" is decided
  by a fixed rule, never by another model: the text contains the name of the fact it should name (A's
  own fact for Found, B's fact after a swap) and not the partner's. Naming the partner's, both, or
  neither is a miss, and the report counts each kind. On random-direction vectors it must name no fact
  from the question set; on a vector from an unrelated question C it must not name the pair's facts.
- Each is run through exactly the stage 3 scoring. It is switched on by default only if it scores at
  least as well as the fixed sentences on the same items (by the stage 1 comparison rule) and stays
  quiet on control vectors. Otherwise it
  stays behind an explicit flag and its output is labelled unverified.
- This stage may end with "free text did not earn its place on this model". That is an acceptable result.

## Calls made by the designer (not decided by the owner; correct any of them)

- The working limits: under 10 GB of memory and about an hour per step. They bound how large a model
  and how many test questions can be used, so they cap "as good as it can be". Looser limits (say an
  overnight scoring run) would allow more questions and more layers.
- The messages translator returns a description chosen from what people actually said in the corpus. It
  never composes a new sentence.
- Package and command name `neuralese`; subcommands `messages` and `thoughts`.
- Python 3.14 with a measured fall-back to 3.12; uv for the environment; PyTorch and `transformers`
  only.
- Translating a round in its own context plus same-target contexts, and scoring on transfer contexts.
- The printed-words rule for "names the fact", and the middle-fact position as the only headline site.
- The transfer measures as the ones that decide the messages verdict; declined messages count as misses.
- `--final` as the only way to score the test split.
- The thoughts model is chosen by stage 0's measurements, not in advance.
- The corpus is downloaded on first use and not committed.
- A separate scoring listener for the messages half.
- Sparse-autoencoder feature labels (available for Gemma 2 2B) are left out for now; they depend on the
  gated model.
- Tests with pytest, written before the code they cover.

## Left to the builder

- Network sizes, message vector width, noise level and training length for the agents, within the time
  and memory limits.
- The inventory frequency threshold and the number of sampled contexts in belief matching.
- Where the two-step questions come from (a public set or a curated table), provided the filtering rules
  above and the stage 0 floors are met.
- Exact wording of the fixed sentence patterns.
- File layout inside the package.

## Honest limits to state in the README

- A good score means the translator is right about what the tests cover. It does not mean it reads
  everything the model is thinking.
- Small models often do not think in separate steps. Where the chosen model does not, the thoughts
  translator will say so and not pretend.
- The messages half translates agents trained here on a colour game, not production AI systems.

## Owner rulings after stage 0

- 2026-12-14 (after stage 3): after an agy consult (agy and the controller both recommending it), the owner ruled on the two open decisions: no stage 2 v2, so stage 2 stands as reported in `docs/measurements/2026-12-stage2.md`; and no further thoughts-half work, so stage 3 stands as reported in `docs/measurements/2026-12-stage3.md` and stage 4 is not run. Considered and not chosen: a development-only diagnostic of matching with several half-A listeners; a full v2 scored once on the already-scored test items; a larger open model for the thoughts half (which would need a model ruling, a fresh stage 0 and the 20 seen development pairs left out); testing the detectors on Qwen.
- 2026-12-14 (stage 3): CPU checks on training questions showed the plain word readout almost never names the middle fact at the end of the middle-fact phrase, and a single-position swap moves the answer only where that phrase ends on the first entity's own name. After an agy consult the owner ruled: amend stage 3 and run a training-only pilot on a rented GPU first, with a stop gate (report to the owner if nothing passes on training questions). The pilot (raw and category-centred word readouts at the phrase end and the last token; single-position, attention-isolated and whole-phrase swaps at layers 0-27; random-direction and unrelated-question controls; the `compare.py` bar on all items and outside the two named categories) found no passing combination. The owner then ruled, with agy agreeing: stage 3 is written up as a negative result scoped to what was tested (`docs/measurements/2026-12-stage3.md`), without a further check of the fitted correction or detectors, and development and test are not scored. Not owner rulings (the controller's calls, open to correction): stage 4 is not run, since it is conditional on stage 3; and since agy ran the model on 18 of the 76 development pairs during planning and printed the text of 2 more, any later thoughts-half use of development leaves those 20 out or discloses them.
- 2026-12-12 (stage 2 plan, `docs/superpowers/plans/2026-12-12-neuralese-stage2-messages.md`, Decisions): the owner ruled, after agy consults: the training games are split 50/50 by game into half A (the translator's listener, init seed 10) and half B (the scoring listener, init seed 20), and the inventory comes from half A; every development choice (the inventory threshold T, the decline cut-offs, the direct baseline's k) is made with the half-A listener, and the scoring listener chooses nothing; a message is declined when its best divergence is above a cut-off set on development by Youden's J, one per condition with real messages against random-direction and unrelated messages pooled (unrelated deranged within the condition), and one for bare vectors with real messages against random-direction vectors only; the direct baseline's pool is every human-correct training round of both halves; there is no cross-target measure, and the agent listener's own target accuracy on the transfer contexts is reported per condition with no pass condition; one score record per measure and condition plus a verdict; the seed figure is the spread of the per-seed margins and an item is a round averaged over seeds and contexts; "no message" scores 1/3; a control vector's agree is measured against the agent's pick for the real message; the channel is normalised before the noise; the human listener is a factored dual encoder.
- 2026-12-12 (stage 2 plan, later): the bare mode above (a vector with no round, over a fixed bank) is removed, so `messages translate --vector` needs `--round`. Measured on development: over a fixed bank of 192 contexts, 1,800 real messages could not be told from random-direction vectors (Youden's J 0.000 on the best divergence, at most 0.047 on four other statistics), and an all-zero vector matched better than real messages; agy reproduced it. Also ruled (agy agreed): `translate --round` accepts only lightness 50, the only lightness in the corpus, and rejects a round with two colours closer than 3.5 in CIEDE2000 (they look the same; 3 of the 47,041 corpus rounds fall under it). The bare-mode text under "Which contexts" above is superseded by this entry.
- 2026-12-12: after the branch review (`docs/measurements/2026-12-stage0-gpu.md`, "After the branch review") the owner ruled: the recorded stage 0 results are kept as recorded; an answer counts only through a clean name, with no fallback to all aliases (facts keep the fallback); stage 3 takes each question's accepted names from `filters.accepted_names`, with the prefix rebuilt from the recorded examples, and drops a recorded pair in which either question has no accepted answer or fact name (training and development: 788 to 780 survivors, 316 outside the two categories), then checks the test floors again; survivors whose answer is written in their own second-step prompt are kept and reported separately.
- 2026-12-11 (later): the thoughts half was resumed on a rented GPU with worked examples (`docs/measurements/2026-12-stage0-gpu.md`). After agy and the controller negotiated it, the owner accepted a bar with two parts and a pass rule for stage 3, and chose the numbers: training and development at least 400 survivors with 160 outside the two largest categories, test at least 100 with 40 outside them (see the selection rule, the test filter and the stage 3 stop condition and concentration rule).
- 2026-12-11: stage 0 found 0 of 506 sampled questions that either candidate model answers under the stage 0 rule (floor: 200); see `docs/measurements/2026-12-stage0.md`. The owner ruled: build the messages half (stage 2) now and park the thoughts half (stages 3 and 4). Stage 2 does not depend on the thoughts model.

## Stand-downs

Review findings that were set aside, with the measurement that settled each.

- REJECTED: "the corpus labels roles in a `sender` column with non-English values, so speaker lines may
  be dropped". Measured on the pinned file: there is no `sender` column; the `role` column holds only
  `speaker` (53,365) and `listener` (4,581); no row has non-ASCII text. The useful part of the same
  finding (wrong-click rounds, rounds with no speaker message, a layout check) was folded.
- REJECTED as a number, folded as a direction: "about 45,000 model runs, certainly several hours". No
  speed has been measured on this machine; stage 0 measures it and sizes the scoring run to fit.
- DISCARDED-BELOW-FLOOR: "the report needs a signal-to-noise figure for the agents' channel". The channel
  design (vector width, noise level) is under "Left to the builder", and a collapsed channel already
  shows as a failed per-condition game gate under "Stop conditions"; the extra diagnostic is the
  builder's to add.
- DISCARDED-BELOW-FLOOR: "the stage 0 end-to-end check does not exercise lens fitting or text
  generation". Both use only PyTorch and `transformers`, which the check under "Stage 0" already
  installs and runs.
- DISCARDED-BELOW-FLOOR (round 3, ten plan-level details such as whether the item interval is a width or
  a half-width, and what a second `--final` run does to the first record): each concerns a value or
  file-handling detail where the document already states the property, under "Stage 1: scoring core",
  and belongs in the line-level plan.
