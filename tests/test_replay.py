"""Replay of the recorded stage 0 run (Qwen, all 36,302 training and development questions) on today's code.

The GPU run recorded every next-token prediction it made. This test feeds those predictions back through
today's question and pair filters, with the pinned CSV and the pinned Qwen tokenizer and no model weights,
and checks that today's code treats every replayed question exactly as the recorded run did, apart from
differences that each have a named cause:

- the position fix (capstone round 1, d16b163) lets 58 questions of two anthem categories reach the model
  that the recorded run removed at `position`; their predictions were never recorded;
- the stricter sharing rule for worked examples leaves 8 questions without a prefix that reached the model
  in the recorded run (7 answered "Athens", whose category's example answer is "Classical Athens");
- the strict clean-name rule for answers (owner ruling 2026-12-12) removes 139 questions that reached the
  model in the recorded run, because their accepted answer names are empty; 4 of them the recorded run kept.

Those are the counts over all 36,302 questions (measured 2026-12-12; no other question differs). The test
replays a fixed slice, so it pins 3 of the 8 and 15 of the 139 by uid (`NO_PREFIX_TODAY`,
`EMPTY_ANSWERS_TODAY`), and the 58 rescued questions in full.

It skips where the pinned CSV or the pinned tokenizer is not cached (CI has neither). For speed it replays a
fixed slice: every question that reached the step-2 prompt or was removed before the model, every example
question, the pinned questions below, and seeded samples of the rest.

What it cannot see: the record holds token ids, not prompt texts, so the replay looks each prediction up by
the prompt today's code builds. A change to the text of the worked-example lines therefore goes unseen
here; `tests/test_examples.py` pins that text (e.g. `test_trailing_period_is_not_doubled`), and rebuilt
prefixes reproduced 288 of 288 recorded predictions on CPU (docs/measurements/2026-12-stage0-gpu.md).
"""

import json
import random
from collections import Counter
from pathlib import Path

import pytest
import torch

from neuralese import fetch, pins
from neuralese.provenance import sha256_file
from neuralese.thoughts import examples as examples_module
from neuralese.thoughts import filters
from neuralese.thoughts.model import LoadedModel
from neuralese.thoughts.questions import load_questions, make_pairs

RECORD = Path(__file__).resolve().parent.parent / "docs/measurements/stage0-gpu/leaks-fixed/count-qwen-36302.json"

RESCUED_CATEGORIES = {"president-cntry-anthem": 32, "anthem-cntry-president": 26}
NO_PREFIX_TODAY = {2560, 3155, 3380}
EMPTY_ANSWERS_TODAY = {
    155,
    2948,
    129451,
    129484,
    129485,
    185704,
    185705,
    310906,
    363742,
    364239,
    364242,
    421931,
    422196,
    422444,
    422699,
}
KEPT_BUT_EMPTY = {129484, 129485, 185704, 185705}


def _tokenizer():
    from transformers import AutoTokenizer

    model_id, revision = pins.MODELS["qwen"]
    try:
        return AutoTokenizer.from_pretrained(
            model_id, revision=revision, cache_dir=fetch.cache_dir() / "models", local_files_only=True
        )
    except OSError:
        pytest.skip("the pinned Qwen tokenizer is not in the cache")


class _NoWeights:
    """Stands in for the model: the filters only read its device (to place token ids)."""

    device = torch.device("cpu")


@pytest.fixture(scope="module")
def replay():
    csv = fetch.cache_dir() / "TwoHopFact.csv"
    if not csv.is_file() or sha256_file(csv) != pins.TWOHOP_SHA256:
        pytest.skip("the pinned TwoHopFact.csv is not in the cache")
    record = json.loads(RECORD.read_text(encoding="utf-8"))  # committed: missing is a failure, not a skip
    assert record["model"] == pins.MODELS["qwen"][0] and record["clean_names"] and record["examples"] == 3
    tokenizer = _tokenizer()

    questions = load_questions(csv)
    by_uid = {q.uid: q for q in questions}
    recorded = {int(uid): set(fields) for uid, fields in record["predictions"].items()}

    two_step_only = sorted(uid for uid, fields in recorded.items() if fields == {"two_step"})
    step1_only = sorted(uid for uid, fields in recorded.items() if fields == {"two_step", "step1"})
    chosen = (
        {uid for uid, fields in recorded.items() if "step2" in fields}
        | {q.uid for q in questions if q.uid not in recorded}
        | {uid for uids in record["example_uids"].values() for uid in uids}
        | NO_PREFIX_TODAY
        | EMPTY_ANSWERS_TODAY
        | set(random.Random(0).sample(two_step_only, 500))
        | set(random.Random(1).sample(step1_only, 500))
    )
    replayed = [q for q in questions if q.uid in chosen]

    examples = {category: tuple(by_uid[uid] for uid in uids) for category, uids in record["example_uids"].items()}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(examples_module, "category_examples", lambda pool, *, shots=3: examples)
        prefixes = examples_module.build_prefixes(replayed, questions, shots=3)

    texts = {"two_step": lambda q: q.prompt, "step1": lambda q: q.step1_prompt, "step2": lambda q: q.step2_prompt}
    answer_of: dict[str, int] = {}
    for uid, fields in record["predictions"].items():
        q, prefix = by_uid[int(uid)], prefixes.get(int(uid))
        if q.uid not in chosen or prefix is None:
            continue
        for field, (token, _) in fields.items():
            prompt = getattr(prefix, field) + texts[field](q)
            assert answer_of.setdefault(prompt, token) == token, "two recorded predictions for one prompt"

    unrecorded: list[str] = []
    never_accepted = len(tokenizer) - 1  # a special token: no name's first token

    def recorded_top(lm, prompts, *, batch_size=16):
        tops = []
        for prompt in prompts:
            if prompt not in answer_of:
                unrecorded.append(prompt)
            tops.append(answer_of.get(prompt, never_accepted))
        return tops

    model_id, revision = pins.MODELS["qwen"]
    lm = LoadedModel(
        model=_NoWeights(), tokenizer=tokenizer, model_id=model_id, revision=revision, number_format="float32"
    )
    asked: dict = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(filters, "top_next_tokens", recorded_top)
        kept, funnel = filters.filter_questions(lm, replayed, prefixes=prefixes, clean_names=True, predictions=asked)
    return {
        "record": record,
        "lm": lm,
        "by_uid": by_uid,
        "chosen": chosen,
        "prefixes": prefixes,
        "recorded": recorded,
        "asked": {uid: set(fields) for uid, fields in asked.items()},
        "kept": kept,
        "funnel": dict((name, count) for name, count, _ in funnel.steps),
        "unrecorded": unrecorded,
    }


def test_replay_asks_the_model_the_same_prompts_as_the_recorded_run(replay):
    recorded, asked = replay["recorded"], replay["asked"]
    differ = {uid for uid in replay["chosen"] if recorded.get(uid, set()) != asked.get(uid, set())}
    rescued = {uid for uid in differ if not recorded.get(uid) and asked.get(uid) == {"two_step"}}
    lost = {uid for uid in differ if recorded.get(uid) and not asked.get(uid)}
    assert differ == rescued | lost
    assert Counter(replay["by_uid"][uid].category for uid in rescued) == RESCUED_CATEGORIES
    assert len(replay["unrecorded"]) == len(rescued)
    assert lost == NO_PREFIX_TODAY | EMPTY_ANSWERS_TODAY
    assert replay["funnel"]["position"] == 0
    assert {name: count for name, count, _ in replay["record"]["question_funnel"]}["position"] == 61


def test_replay_names_the_cause_of_each_question_that_no_longer_reaches_the_model(replay):
    prefixes, by_uid = replay["prefixes"], replay["by_uid"]
    assert all(uid not in prefixes for uid in NO_PREFIX_TODAY)
    assert {by_uid[uid].answer for uid in NO_PREFIX_TODAY} == {"Athens"}
    category = {by_uid[uid].category for uid in NO_PREFIX_TODAY}
    assert category == {"novel-author-birthcity"}
    assert "Classical Athens" in {
        by_uid[uid].answer for uid in replay["record"]["example_uids"]["novel-author-birthcity"]
    }
    for uid in EMPTY_ANSWERS_TODAY:
        names = filters.accepted_names(by_uid[uid], prefixes[uid].two_step)
        assert names.answers == () and names.facts != ()


def test_replay_keeps_the_recorded_questions_but_the_four_with_no_accepted_answer(replay):
    kept = {q.uid for q in replay["kept"]}
    assert kept == set(replay["record"]["kept_uids"]) - KEPT_BUT_EMPTY
    assert len(kept) == 1208


def test_pairing_the_recorded_survivors_gives_the_recorded_pairs(replay):
    record, by_uid = replay["record"], replay["by_uid"]
    pairs, funnel = filters.filter_pairs(
        replay["lm"], make_pairs([by_uid[uid] for uid in record["kept_uids"]], seed=record["seed"]), clean_names=True
    )
    assert [[a.uid, b.uid] for a, b in pairs] == record["pair_uids"]
    assert [(name, count) for name, count, _ in funnel.steps] == [
        (name, count) for name, count, _ in record["pair_funnel"]
    ]


def test_stage3_drops_exactly_the_four_pairs_with_no_accepted_answer(replay):
    record, by_uid, prefixes = replay["record"], replay["by_uid"], replay["prefixes"]

    def named(uid):
        names = filters.accepted_names(by_uid[uid], prefixes[uid].two_step)
        return bool(names.answers) and bool(names.facts)

    kept_pairs = [pair for pair in record["pair_uids"] if named(pair[0]) and named(pair[1])]
    dropped = [pair for pair in record["pair_uids"] if pair not in kept_pairs]
    assert {uid for pair in dropped for uid in pair} & KEPT_BUT_EMPTY == KEPT_BUT_EMPTY
    assert len(dropped) == 4 and len(kept_pairs) == 390
    outside = sum(by_uid[uid].category not in pins.CONCENTRATED_CATEGORIES for pair in kept_pairs for uid in pair)
    assert 2 * len(kept_pairs) == 780 and outside == 316
