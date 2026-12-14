import pickle
import time
import torch
from collections import Counter
from neuralese.thoughts.model import load_model, capture, read_out, run_replaced, n_layers
from neuralese.thoughts.positions import phrase_end
from neuralese.thoughts.filters import accepted_names, first_tokens

with open("/tmp/agy-neuralese-stage3/cache.pkl", "rb") as f:
    cache = pickle.load(f)

kept_pairs = cache["kept_pairs"]
prefixes = cache["prefixes"]
dev_pairs = [(qa, qb, na, nb) for qa, qb, na, nb in kept_pairs if qa.split == "development"]

print(f"Dev pairs: {len(dev_pairs)} ({2*len(dev_pairs)} survivors)")
print("\nSample dev pairs (one per top-6 categories):")
seen_cats = set()
for qa, qb, na, nb in dev_pairs:
    if qa.category not in seen_cats:
        seen_cats.add(qa.category)
        print(f"  [{qa.category}] A({qa.uid}): prompt={qa.prompt!r} | phrase={qa.phrase!r} | fact={qa.fact!r} | ans={qa.answer!r}")
        print(f"               B({qb.uid}): prompt={qb.prompt!r} | phrase={qb.phrase!r} | fact={qb.fact!r} | ans={qb.answer!r}")
    if len(seen_cats) >= 8:
        break

t0 = time.perf_counter()
lm = load_model("qwen", "float32", device="cpu")
print(f"\nLoaded qwen float32 on cpu in {time.perf_counter() - t0:.2f}s, n_layers={n_layers(lm)}")

# Check phrase_end token identity across all 76 dev pairs (fast: tokenizer only!)
same_last_tok = 0
last_tok_examples = []
phrase_tok_lens = []
for qa, qb, na, nb in dev_pairs:
    pa = prefixes[qa.category] + qa.prompt
    pb = prefixes[qb.category] + qb.prompt
    ia = phrase_end(lm, pa, qa.phrase)
    ib = phrase_end(lm, pb, qb.phrase)
    enca = lm.tokenizer(pa, return_offsets_mapping=True, add_special_tokens=False)
    encb = lm.tokenizer(pb, return_offsets_mapping=True, add_special_tokens=False)
    ta = enca["input_ids"][ia]
    tb = encb["input_ids"][ib]
    if ta == tb:
        same_last_tok += 1
        if len(last_tok_examples) < 5:
            last_tok_examples.append((qa.category, qa.phrase, qb.phrase, lm.tokenizer.decode([ta])))
    for q, p_txt in ((qa, pa), (qb, pb)):
        idx = p_txt.lower().find(q.phrase.lower())
        enc = lm.tokenizer(p_txt, return_offsets_mapping=True, add_special_tokens=False)
        phrase_tok_lens.append(sum(1 for s, e in enc["offset_mapping"] if e > idx and s < idx + len(q.phrase)))

print(f"\nDev pairs where phrase_end token_id(A) == token_id(B): {same_last_tok} / {len(dev_pairs)}")
print("  examples:", last_tok_examples)
print(f"Phrase token lengths (dev): min={min(phrase_tok_lens)}, max={max(phrase_tok_lens)}, median={sorted(phrase_tok_lens)[len(phrase_tok_lens)//2]}")

# Now time capture on 2 dev pairs (4 prompts) across all 29 layers!
sample_pairs = []
for cat in ("person-birthcity-cntry", "univ-hqcity-cntry", "novel-author-birthcity"):
    for pair in dev_pairs:
        if pair[0].category == cat:
            sample_pairs.append(pair)
            break

for qa, qb, na, nb in sample_pairs:
    pa = prefixes[qa.category] + qa.prompt
    pb = prefixes[qb.category] + qb.prompt
    ia = phrase_end(lm, pa, qa.phrase)
    ib = phrase_end(lm, pb, qb.phrase)
    t1 = time.perf_counter()
    ca = capture(lm, pa)
    cb = capture(lm, pb)
    print(f"\nCaptured pair ({qa.uid}, {qb.uid}) [{qa.category}] in {time.perf_counter() - t1:.2f}s (seqA={len(ca.input_ids)}, posA={ia}; seqB={len(cb.input_ids)}, posB={ib})")
    fa_toks = first_tokens(lm, na.facts)
    fb_toks = first_tokens(lm, nb.facts)
    aa_toks = first_tokens(lm, na.answers)
    ab_toks = first_tokens(lm, nb.answers)
    # Check raw logitlens at posA and last pos across layers for A
    print("  Layer | posA top3 (p) | posA fact_rank | posA ans_rank | last_pos top1 | swap(B->A) top1_ans")
    for l in [0, 7, 14, 18, 21, 24, 26, 27, 28]:
        probs_p = torch.softmax(read_out(lm, ca.vectors[l, ia]), dim=-1)
        top_p = torch.topk(probs_p, 3)
        top_str = ", ".join(f"{lm.tokenizer.decode([int(i)])!r}({float(v):.2f})" for v, i in zip(top_p.values, top_p.indices))
        order_p = torch.argsort(probs_p, descending=True)
        # best rank (0-indexed)
        rank_map = {int(tid): r for r, tid in enumerate(order_p[:2000].tolist())}
        f_rank = min((rank_map.get(t, 9999) for t in fa_toks), default=9999)
        a_rank = min((rank_map.get(t, 9999) for t in aa_toks), default=9999)

        probs_last = torch.softmax(read_out(lm, ca.vectors[l, -1]), dim=-1)
        last_top = int(probs_last.argmax())
        last_str = f"{lm.tokenizer.decode([last_top])!r}({float(probs_last[last_top]):.2f})"

        swap_logits = run_replaced(lm, pa, l, ia, cb.vectors[l, ib])
        swap_top = int(swap_logits.argmax())
        moved = "B!" if swap_top in ab_toks else ("A" if swap_top in aa_toks else "other")
        swap_str = f"{lm.tokenizer.decode([swap_top])!r}({moved})"
        print(f"  L{l:02d}   | {top_str:40s} | {f_rank:5d} | {a_rank:5d} | {last_str:18s} | {swap_str}")
