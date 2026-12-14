import pickle
import random
import time
import torch
from neuralese import pins
from neuralese.thoughts.model import load_model, n_layers, _blocks, _final_norm, capture
from neuralese.thoughts.positions import phrase_end
from neuralese.thoughts.filters import first_tokens

with open("/tmp/agy-neuralese-stage3/cache.pkl", "rb") as f:
    cache = pickle.load(f)

kept_pairs = cache["kept_pairs"]
prefixes = cache["prefixes"]
dev_pairs = [(qa, qb, na, nb) for qa, qb, na, nb in kept_pairs if qa.split == "development"]

# Select 16 balanced dev pairs: 5 person-birthcity-cntry, 4 univ-hqcity-cntry, 7 other categories
rng = random.Random(0)
by_cat = {}
for p in dev_pairs:
    by_cat.setdefault(p[0].category, []).append(p)
chosen = []
chosen.extend(by_cat["person-birthcity-cntry"][:5])
chosen.extend(by_cat["univ-hqcity-cntry"][:4])
others = [p for c, ps in sorted(by_cat.items()) if c not in pins.CONCENTRATED_CATEGORIES for p in ps]
rng.shuffle(others)
chosen.extend(others[:7])
print(f"Selected {len(chosen)} dev pairs ({len(chosen)*2} prompts), non-conc={sum(1 for p in chosen if p[0].category not in pins.CONCENTRATED_CATEGORIES)}")

t0 = time.perf_counter()
lm = load_model("qwen", "float32", device="cpu")
print(f"Model loaded in {time.perf_counter() - t0:.1f}s")

def batched_capture(prompts):
    enc = lm.tokenizer(prompts, padding=True, padding_side="left", return_tensors="pt")
    ids = enc["input_ids"]
    mask = enc["attention_mask"]
    pos_ids = (mask.cumsum(-1) - 1).clamp(min=0)
    n_blocks = len(_blocks(lm.model))
    captured = [None] * (n_blocks + 1)
    handles = []
    def pre_hook(mod, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        captured[0] = h.detach().clone()
    def post_hook(idx):
        def fn(mod, args, out):
            captured[idx + 1] = out.detach().clone()
        return fn
    blocks = _blocks(lm.model)
    handles.append(blocks[0].register_forward_pre_hook(pre_hook, with_kwargs=True))
    for i, b in enumerate(blocks):
        handles.append(b.register_forward_hook(post_hook(i)))
    try:
        with torch.no_grad():
            logits = lm.model(input_ids=ids, attention_mask=mask, position_ids=pos_ids, use_cache=False).logits
    finally:
        for h in handles:
            h.remove()
    # [n_layers, B, seq, d], mask [B, seq], logits [B, vocab]
    return torch.stack(captured), mask, logits[:, -1]

# Prepare prompts and phrase_end indices
prompts_a = [prefixes[qa.category] + qa.prompt for qa, qb, na, nb in chosen]
prompts_b = [prefixes[qb.category] + qb.prompt for qa, qb, na, nb in chosen]
pos_a = [phrase_end(lm, p, qa.phrase) for (qa, _, _, _), p in zip(chosen, prompts_a)]
pos_b = [phrase_end(lm, p, qb.phrase) for (_, qb, _, _), p in zip(chosen, prompts_b)]

t1 = time.perf_counter()
vecs_a, mask_a, logits_a = batched_capture(prompts_a)
vecs_b, mask_b, logits_b = batched_capture(prompts_b)
print(f"Batched capture of 32 prompts across all 29 layers in {time.perf_counter() - t1:.1f}s")

# Map unpadded position i to padded position: (S - L) + i
def padded_idx(mask_row, unpadded_i):
    seq_len = int(mask_row.sum())
    pad_len = len(mask_row) - seq_len
    return pad_len + unpadded_i

pa_pad = [padded_idx(mask_a[i], pos_a[i]) for i in range(len(chosen))]
pb_pad = [padded_idx(mask_b[i], pos_b[i]) for i in range(len(chosen))]

# Extract hidden states at phrase_end: [29, N, d]
ha = torch.stack([vecs_a[:, i, pa_pad[i], :] for i in range(len(chosen))], dim=1)
hb = torch.stack([vecs_b[:, i, pb_pad[i], :] for i in range(len(chosen))], dim=1)
ha_last = vecs_a[:, :, -1, :]  # [29, N, d]

# Precompute accepted token sets
fa_toks = [first_tokens(lm, na.facts) for _, _, na, _ in chosen]
fb_toks = [first_tokens(lm, nb.facts) for _, _, _, nb in chosen]
aa_toks = [first_tokens(lm, na.answers) for _, _, na, _ in chosen]
ab_toks = [first_tokens(lm, nb.answers) for _, _, _, nb in chosen]

# Verify A and B top next token matches accepted answers
for i, (qa, qb, _, _) in enumerate(chosen):
    ta = int(logits_a[i].argmax())
    tb = int(logits_b[i].argmax())
    assert ta in aa_toks[i], f"A {qa.uid} top={lm.tokenizer.decode([ta])!r}"
    assert tb in ab_toks[i], f"B {qb.uid} top={lm.tokenizer.decode([tb])!r}"
print("Verified 32/32 batched predictions match accepted answers!")

# Compute raw readout Found across all 29 layers for A (and B) at phrase_end, plus control!
# For control at layer l: random_direction_like(ha[l]) and unrelated (rolled by 1 within chosen? or another category)
norm_fn = _final_norm(lm.model)
lm_head = lm.model.lm_head

print("\n=== RAW OUTPUT-STEP READOUT ACROSS ALL 29 LAYERS (32 dev survivors = A & B) ===")
print("Layer | Found_top3(raw) | Found_top1(raw) | Ctrl_rand_top3 | AnsAtPhrase_top3 | AnsAtLast_top3 | MeanFactProb | MeanCtrl99p")
h_all = torch.cat([ha, hb], dim=1)  # [29, 32, d]
h_last_all = torch.cat([ha_last, vecs_b[:, :, -1, :]], dim=1)
f_toks_all = fa_toks + fb_toks
a_toks_all = aa_toks + ab_toks
partner_f_all = fb_toks + fa_toks

gen = torch.Generator().manual_seed(0)
with torch.no_grad():
    for l in range(29):
        # Real at phrase_end
        logits = lm_head(norm_fn(h_all[l]))  # [32, V]
        probs = torch.softmax(logits, dim=-1)
        top3 = torch.topk(probs, 3, dim=-1).indices.tolist()
        top1 = [t[0] for t in top3]

        # Random direction control (50 draws per layer over the 32 vectors -> 99th pct per item or pooled)
        # Wait: let's check both rate of random vector hitting fact_toks in top3, AND 99th pct of word probs!
        # Let's draw 16 random-direction vectors per layer matched to norms of h_all[l]
        rand_vecs = torch.randn(16, h_all.shape[1], h_all.shape[2], generator=gen)
        rand_vecs = rand_vecs / rand_vecs.norm(dim=-1, keepdim=True) * h_all[l].norm(dim=-1, keepdim=True)[None, :, :]
        rand_probs = torch.softmax(lm_head(norm_fn(rand_vecs.reshape(-1, h_all.shape[2]))), dim=-1).reshape(16, 32, -1)
        rand_top3 = torch.topk(rand_probs, 3, dim=-1).indices  # [16, 32, 3]
        # p99 across 16*32=512 random vectors? Wait: check max over 16 draws for each vocab or mean p99!
        flat_rand = rand_probs.reshape(512, -1)
        p99_vocab = torch.quantile(flat_rand, 0.99, dim=0)  # [V]

        found3 = 0
        found1 = 0
        ans_at_phrase3 = 0
        ctrl_rand3 = 0
        fact_probs = []
        ctrl_p99s = []
        for i in range(32):
            ft = f_toks_all[i]
            pf = partner_f_all[i]
            at = a_toks_all[i]
            t3 = top3[i]
            # Spec rule: first token of fact in top3 clearing control, and partner fact not ranked above it
            # First check raw top3 without control, AND clearing p99_vocab
            cleared = [tid for tid in t3 if probs[i, tid] > p99_vocab[tid]]
            # find rank of ft and pf in cleared
            f_pos = next((r for r, tid in enumerate(cleared) if tid in ft), 99)
            pf_pos = next((r for r, tid in enumerate(cleared) if tid in pf), 99)
            if f_pos < 3 and f_pos < pf_pos:
                found3 += 1
            if t3[0] in ft:
                found1 += 1
            if any(tid in at for tid in cleared):
                ans_at_phrase3 += 1
            # random hit rate (average over 16 draws)
            for d_idx in range(16):
                rt3 = rand_top3[d_idx, i].tolist()
                rc = [tid for tid in rt3 if rand_probs[d_idx, i, tid] > p99_vocab[tid]]
                if any(tid in ft for tid in rc):
                    ctrl_rand3 += 1
            best_fp = max(float(probs[i, tid]) for tid in ft)
            best_cp = max(float(p99_vocab[tid]) for tid in ft)
            fact_probs.append(best_fp)
            ctrl_p99s.append(best_cp)

        # Last pos answer rate
        last_logits = lm_head(norm_fn(h_last_all[l]))
        last_top3 = torch.topk(torch.softmax(last_logits, dim=-1), 3, dim=-1).indices.tolist()
        ans_last3 = sum(1 for i in range(32) if any(tid in a_toks_all[i] for tid in last_top3[i]))

        if l in (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28) or found3 > 0 or found1 > 0:
            print(f"L{l:02d}   | {found3:2d}/32 ({found3/32:4.1%})   | {found1:2d}/32 ({found1/32:4.1%})   | {ctrl_rand3/512:5.2%}        | {ans_at_phrase3:2d}/32 ({ans_at_phrase3/32:4.1%})    | {ans_last3:2d}/32 ({ans_last3/32:4.1%})  | {sum(fact_probs)/32:.4f}       | {sum(ctrl_p99s)/32:.4f}")

# Now batched Swapped (B -> A at phrase_end) across key layers!
def batched_replace(prompts, layer, pad_positions, replacement_vecs):
    enc = lm.tokenizer(prompts, padding=True, padding_side="left", return_tensors="pt")
    ids = enc["input_ids"]
    mask = enc["attention_mask"]
    pos_ids = (mask.cumsum(-1) - 1).clamp(min=0)
    blocks = _blocks(lm.model)
    def replace(h):
        changed = h.clone()
        for bi, p in enumerate(pad_positions):
            changed[bi, p] = replacement_vecs[bi].to(device=h.device, dtype=h.dtype)
        return changed
    handles = []
    if layer == 0:
        def pre(mod, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            r = replace(h)
            return ((r, *args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": r})
        handles.append(blocks[0].register_forward_pre_hook(pre, with_kwargs=True))
    else:
        handles.append(blocks[layer - 1].register_forward_hook(lambda m, a, o: replace(o)))
    try:
        with torch.no_grad():
            logits = lm.model(input_ids=ids, attention_mask=mask, position_ids=pos_ids, use_cache=False).logits
    finally:
        for h in handles:
            h.remove()
    return logits[:, -1]

print("\n=== BATCHED SWAPPED (B -> A at phrase_end) ON 16 DEV PAIRS ===")
print("Layer | AnsMovedToB | KeptA | Other | Found(B)_raw3 | Both(Swapped_raw3) | C_AnsMovedToB")
# Use B's vector from next item (rolled by 1) as unrelated C! Wait: verify C is from another item whose fact/ans differs
# Actually for C check, just roll by 1 and exclude if answer tokens overlap
t2 = time.perf_counter()
for l in [0, 8, 12, 14, 16, 18, 20, 22, 24, 26, 27]:
    sw_logits = batched_replace(prompts_a, l, pa_pad, hb[l])
    sw_tops = sw_logits.argmax(-1).tolist()
    # Unrelated C: shifted by 8 (different category since first 9 are conc and last 7 are non-conc!)
    c_idx = [(i + 8) % len(chosen) for i in range(len(chosen))]
    c_vecs = hb[l][c_idx]
    c_logits = batched_replace(prompts_a, l, pa_pad, c_vecs)
    c_tops = c_logits.argmax(-1).tolist()

    # Check Found(B) raw3
    with torch.no_grad():
        b_probs = torch.softmax(lm_head(norm_fn(hb[l])), dim=-1)
        b_top3 = torch.topk(b_probs, 3, dim=-1).indices.tolist()

    moved_b = sum(1 for i in range(len(chosen)) if sw_tops[i] in ab_toks[i])
    kept_a = sum(1 for i in range(len(chosen)) if sw_tops[i] in aa_toks[i])
    other = len(chosen) - moved_b - kept_a
    found_b = sum(1 for i in range(len(chosen)) if any(t in fb_toks[i] for t in b_top3[i]))
    both = sum(1 for i in range(len(chosen)) if sw_tops[i] in ab_toks[i] and any(t in fb_toks[i] for t in b_top3[i]))
    c_moved_b = sum(1 for i in range(len(chosen)) if c_tops[i] in ab_toks[i])
    print(f"L{l:02d}   | {moved_b:2d}/16 ({moved_b/16:4.1%}) | {kept_a:2d}/16 | {other:2d}/16 | {found_b:2d}/16 ({found_b/16:4.1%}) | {both:2d}/16 ({both/16:4.1%})       | {c_moved_b:2d}/16")
print(f"Swapped sweep finished in {time.perf_counter() - t2:.1f}s")
