import json
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer, AutoConfig
from neuralese import pins, fetch
from neuralese.thoughts.questions import load_questions, fact_names
from neuralese.thoughts.filters import accepted_names, first_tokens
from neuralese.thoughts.examples import _line

d = json.load(open("docs/measurements/stage0-gpu/leaks-fixed/count-qwen-36302.json"))
qs = load_questions(fetch.cache_dir() / "TwoHopFact.csv", allow_test=False)
by_uid = {q.uid: q for q in qs}

model_id, revision = pins.MODELS["qwen"]
cache = fetch.cache_dir() / "models"
tok = AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=cache)
cfg = AutoConfig.from_pretrained(model_id, revision=revision, cache_dir=cache)
print("Qwen config:", "hidden_size=", cfg.hidden_size, "num_hidden_layers=", cfg.num_hidden_layers, "vocab_size=", cfg.vocab_size)

ex_uids = d["example_uids"]
prefixes = {}
for cat, uids in ex_uids.items():
    exs = [by_uid[u] for u in uids]
    prefixes[cat] = "".join(_line(e.prompt, e.answer) for e in exs)

kept_pairs = []
dropped_pairs = []
for a_uid, b_uid in d["pair_uids"]:
    qa, qb = by_uid[a_uid], by_uid[b_uid]
    na = accepted_names(qa, prefixes[qa.category])
    nb = accepted_names(qb, prefixes[qb.category])
    if na.facts and na.answers and nb.facts and nb.answers:
        kept_pairs.append((qa, qb, na, nb))
    else:
        dropped_pairs.append((qa, qb, na, nb))

print(f"\nKept pairs: {len(kept_pairs)} ({2*len(kept_pairs)} survivors); Dropped pairs: {len(dropped_pairs)}")
for qa, qb, na, nb in dropped_pairs:
    print(f"  Dropped pair: ({qa.uid}, {qb.uid}) split={qa.split} cat={qa.category} | A facts={na.facts} ans={na.answers} | B facts={nb.facts} ans={nb.answers}")

for split in ("train", "development"):
    sp = [(qa, qb) for qa, qb, _, _ in kept_pairs if qa.split == split]
    cats = Counter(q.category for pair in sp for q in pair)
    pair_cats = Counter(qa.category for qa, qb in sp)
    rels = Counter(q.relation for pair in sp for q in pair)
    hold = Counter(q.relation for pair in sp for q in pair if q.detector_holdout)
    non_conc = sum(1 for pair in sp for q in pair if q.category not in pins.CONCENTRATED_CATEGORIES)
    uniq_facts = len({q.fact_id for pair in sp for q in pair})
    uniq_ans = len({q.answer for pair in sp for q in pair})
    print(f"\n=== Split {split}: {len(sp)} pairs ({2*len(sp)} survivors), non-concentrated: {non_conc}, uniq_facts: {uniq_facts}, uniq_ans: {uniq_ans} ===")
    print("  categories (survivors):", dict(cats.most_common()))
    print("  categories with 1 pair in this split:", [c for c, n in pair_cats.items() if n == 1])
    print("  categories with <=2 pairs in this split:", [(c, n) for c, n in pair_cats.items() if n <= 2])
    print("  relations:", dict(rels.most_common()))
    print("  holdout relations:", dict(hold))

# Check F5 same-category C availability in development (and train)
# Suppose for a pair (A, B) in split S, we need C in S (or in all kept_pairs? or all kept_uids?)
# from the same category, not A or B, whose fact and answer first tokens differ from both A's and B's.
class DummyLM:
    tokenizer = tok

for split in ("train", "development"):
    sp = [(qa, qb, na, nb) for qa, qb, na, nb in kept_pairs if qa.split == split]
    no_c_same_split = []
    no_c_any_split = []
    all_kept_qs = [(q, accepted_names(q, prefixes[q.category])) for pair in kept_pairs for q in pair[:2]]
    sp_qs = [(q, n) for qa, qb, na, nb in sp for q, n in ((qa, na), (qb, nb))]
    for qa, qb, na, nb in sp:
        ab_fact_toks = first_tokens(DummyLM, na.facts) | first_tokens(DummyLM, nb.facts)
        ab_ans_toks = first_tokens(DummyLM, na.answers) | first_tokens(DummyLM, nb.answers)
        c_same = [
            q for q, n in sp_qs
            if q.category == qa.category and q.uid not in (qa.uid, qb.uid)
            and not (first_tokens(DummyLM, n.facts) & ab_fact_toks)
            and not (first_tokens(DummyLM, n.answers) & ab_ans_toks)
        ]
        c_any = [
            q for q, n in all_kept_qs
            if q.category == qa.category and q.uid not in (qa.uid, qb.uid)
            and not (first_tokens(DummyLM, n.facts) & ab_fact_toks)
            and not (first_tokens(DummyLM, n.answers) & ab_ans_toks)
        ]
        if not c_same:
            no_c_same_split.append((qa.uid, qb.uid, qa.category))
        if not c_any:
            no_c_any_split.append((qa.uid, qb.uid, qa.category))
    print(f"\nF5 check ({split}): pairs with NO same-category C in {split}: {len(no_c_same_split)} / {len(sp)}")
    if no_c_same_split:
        print("  examples:", no_c_same_split[:15])
    print(f"F5 check ({split}): pairs with NO same-category C across train+dev kept_pairs: {len(no_c_any_split)} / {len(sp)}")
    if no_c_any_split:
        print("  examples:", no_c_any_split[:15])

# Check phrase token lengths and step-2 tail lengths for dev pairs (F9 & Q3)
dev_sp = [(qa, qb) for qa, qb, _, _ in kept_pairs if qa.split == "development"]
same_phrase_len = 0
tail_lens = []
for qa, qb in dev_sp:
    pa_toks = tok(qa.phrase, add_special_tokens=False).input_ids
    pb_toks = tok(qb.phrase, add_special_tokens=False).input_ids
    if len(pa_toks) == len(pb_toks):
        same_phrase_len += 1
    for q in (qa, qb):
        full = prefixes[q.category] + q.prompt
        idx = full.lower().find(q.phrase.lower())
        tail = full[idx + len(q.phrase):]
        tail_lens.append(len(tok(tail, add_special_tokens=False).input_ids))
print(f"\nF9 dev pairs with same phrase token count (bare phrase): {same_phrase_len} / {len(dev_sp)}")
print(f"Dev tail token lengths after phrase: min={min(tail_lens)}, max={max(tail_lens)}, counts={dict(Counter(tail_lens).most_common(10))}")
