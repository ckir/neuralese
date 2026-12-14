import json
import pickle
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer, AutoConfig
from neuralese import pins, fetch
from neuralese.thoughts.questions import load_questions
from neuralese.thoughts.filters import accepted_names, first_tokens
from neuralese.thoughts.examples import _line

d = json.load(open("docs/measurements/stage0-gpu/leaks-fixed/count-qwen-36302.json"))
qs = load_questions(fetch.cache_dir() / "TwoHopFact.csv", allow_test=False)
by_uid = {q.uid: q for q in qs}

model_id, revision = pins.MODELS["qwen"]
cache = fetch.cache_dir() / "models"
tok = AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=cache, local_files_only=True)

ex_uids = d["example_uids"]
prefixes = {}
for cat, uids in ex_uids.items():
    exs = [by_uid[u] for u in uids]
    prefixes[cat] = "".join(_line(e.prompt, e.answer) for e in exs)

kept_pairs = []
for a_uid, b_uid in d["pair_uids"]:
    qa, qb = by_uid[a_uid], by_uid[b_uid]
    na = accepted_names(qa, prefixes[qa.category])
    nb = accepted_names(qb, prefixes[qb.category])
    if na.facts and na.answers and nb.facts and nb.answers:
        kept_pairs.append((qa, qb, na, nb))

# Save compact cache to /tmp so later probes don't reload 90MB CSV
kept_qs = [by_uid[u] for u in d["kept_uids"]]
with open("/tmp/agy-neuralese-stage3/cache.pkl", "wb") as f:
    pickle.dump({"kept_pairs": kept_pairs, "prefixes": prefixes, "kept_qs": kept_qs, "ex_uids": ex_uids}, f)

class DummyLM:
    tokenizer = tok

# Precompute token sets once
fact_toks_of = {}
ans_toks_of = {}
for q in kept_qs:
    if q.category in prefixes:
        n = accepted_names(q, prefixes[q.category])
        fact_toks_of[q.uid] = first_tokens(DummyLM, n.facts)
        ans_toks_of[q.uid] = first_tokens(DummyLM, n.answers)

for split in ("train", "development"):
    sp = [(qa, qb, na, nb) for qa, qb, na, nb in kept_pairs if qa.split == split]
    sp_qs = [q for qa, qb, _, _ in sp for q in (qa, qb)]
    all_pair_qs = [q for qa, qb, _, _ in kept_pairs for q in (qa, qb)]
    no_c_same_split_pairs = []
    no_c_same_split_kept = []
    no_c_any_split_pairs = []
    sp_kept_qs = [q for q in kept_qs if q.split == split and q.uid in fact_toks_of and fact_toks_of[q.uid] and ans_toks_of[q.uid]]
    for qa, qb, _, _ in sp:
        ab_f = fact_toks_of[qa.uid] | fact_toks_of[qb.uid]
        ab_a = ans_toks_of[qa.uid] | ans_toks_of[qb.uid]
        c_same_pair = [
            q for q in sp_qs
            if q.category == qa.category and q.uid not in (qa.uid, qb.uid)
            and not (fact_toks_of[q.uid] & ab_f) and not (ans_toks_of[q.uid] & ab_a)
        ]
        c_same_kept = [
            q for q in sp_kept_qs
            if q.category == qa.category and q.uid not in (qa.uid, qb.uid)
            and not (fact_toks_of[q.uid] & ab_f) and not (ans_toks_of[q.uid] & ab_a)
        ]
        c_any = [
            q for q in all_pair_qs
            if q.category == qa.category and q.uid not in (qa.uid, qb.uid)
            and not (fact_toks_of[q.uid] & ab_f) and not (ans_toks_of[q.uid] & ab_a)
        ]
        if not c_same_pair:
            no_c_same_split_pairs.append((qa.uid, qb.uid, qa.category))
        if not c_same_kept:
            no_c_same_split_kept.append((qa.uid, qb.uid, qa.category))
        if not c_any:
            no_c_any_split_pairs.append((qa.uid, qb.uid, qa.category))
    print(f"F5 ({split}): no C in same-split pair survivors: {len(no_c_same_split_pairs)}/{len(sp)} -> {no_c_same_split_pairs}")
    print(f"F5 ({split}): no C in same-split kept_uids: {len(no_c_same_split_kept)}/{len(sp)} -> {no_c_same_split_kept}")
    print(f"F5 ({split}): no C in train+dev pair survivors: {len(no_c_any_split_pairs)}/{len(sp)} -> {no_c_any_split_pairs}")

# F9 and tail tokens
dev_sp = [(qa, qb) for qa, qb, _, _ in kept_pairs if qa.split == "development"]
same_phrase_len = 0
tail_lens = []
for qa, qb in dev_sp:
    # Check phrase tokens inside full prompt (contextual tokenization!)
    def phrase_tok_len(q):
        full = prefixes[q.category] + q.prompt
        idx = full.lower().find(q.phrase.lower())
        enc = tok(full, return_offsets_mapping=True, add_special_tokens=False)
        p_start, p_end = idx, idx + len(q.phrase)
        return sum(1 for s, e in enc["offset_mapping"] if e > p_start and s < p_end)
    if phrase_tok_len(qa) == phrase_tok_len(qb):
        same_phrase_len += 1
    for q in (qa, qb):
        full = prefixes[q.category] + q.prompt
        idx = full.lower().find(q.phrase.lower())
        tail = full[idx + len(q.phrase):]
        tail_lens.append(len(tok(tail, add_special_tokens=False).input_ids))
print(f"\nF9 dev pairs with same phrase token count (in prompt context): {same_phrase_len} / {len(dev_sp)}")
print(f"Dev tail token lengths after phrase: min={min(tail_lens)}, max={max(tail_lens)}, counts={dict(Counter(tail_lens).most_common())}")

# Check step2_prompt leaks among dev & train
step2_leaks = {"train": 0, "development": 0}
for qa, qb, _, _ in kept_pairs:
    for q in (qa, qb):
        if q.answer.lower() in q.step2_prompt.lower():
            step2_leaks[q.split] += 1
print("step2_prompt answer substring counts:", step2_leaks)
