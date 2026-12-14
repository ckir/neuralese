import collections, pickle, random, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from neuralese import pins, fetch
from neuralese.thoughts.model import LoadedModel, _blocks, _final_norm, read_out
from neuralese.thoughts.positions import phrase_end
from neuralese.thoughts.filters import first_tokens
from neuralese.scoring.controls import random_direction_like

torch.set_num_threads(4)
d = pickle.load(open("/tmp/agy-neuralese-stage3/train_only.pkl", "rb"))
train_pairs, prefix, swap20 = d["train_pairs"], d["prefix"], d["swap20"]

t0 = time.perf_counter()
model_id, rev = pins.MODELS["qwen"]
mdir = fetch.cache_dir() / "models"
model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=torch.float32, cache_dir=mdir, local_files_only=True).eval()
tok = AutoTokenizer.from_pretrained(model_id, revision=rev, cache_dir=mdir, local_files_only=True)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
lm = LoadedModel(model, tok, model_id, rev, "float32", "cpu")
blocks = _blocks(model)
L = len(blocks) + 1
print(f"Loaded in {time.perf_counter()-t0:.1f}s", flush=True)

def batched_capture_at(prompts, positions):
    # Returns [L, N, d] vectors at each prompt's target position, plus mask & logits_last
    out_vecs = []
    for s in range(0, len(prompts), 8):
        bp = prompts[s:s+8]
        bpos = positions[s:s+8]
        enc = tok(bp, padding=True, padding_side="left", return_tensors="pt")
        ids, mask = enc["input_ids"], enc["attention_mask"]
        pos_ids = (mask.cumsum(-1) - 1).clamp(min=0)
        cap = [None] * L
        hs = [blocks[0].register_forward_pre_hook(lambda m, a, kw: cap.__setitem__(0, (a[0] if a else kw["hidden_states"]).detach().clone()), with_kwargs=True)]
        for i, b in enumerate(blocks):
            hs.append(b.register_forward_hook(lambda m, a, o, idx=i: cap.__setitem__(idx + 1, o.detach().clone())))
        try:
            with torch.no_grad():
                model(input_ids=ids, attention_mask=mask, position_ids=pos_ids, use_cache=False)
        finally:
            for h in hs:
                h.remove()
        stacked = torch.stack(cap)  # [L, B, seq, d]
        for bi in range(len(bp)):
            off = int(mask.shape[1] - int(mask[bi].sum()))
            out_vecs.append(stacked[:, bi, off + bpos[bi], :])  # [L, d]
    return torch.stack(out_vecs, dim=1)  # [L, N, d]

def batched_replace(prompts, layer, pos_list, vecs):
    logits_out = []
    for s in range(0, len(prompts), 8):
        bp = prompts[s:s+8]
        bpos = pos_list[s:s+8]
        bvec = vecs[s:s+8]
        enc = tok(bp, padding=True, padding_side="left", return_tensors="pt")
        ids, mask = enc["input_ids"], enc["attention_mask"]
        pos_ids = (mask.cumsum(-1) - 1).clamp(min=0)
        offs = [int(mask.shape[1] - int(mask[bi].sum())) for bi in range(len(bp))]
        def rep(h):
            ch = h.clone()
            for bi in range(len(bp)):
                ch[bi, offs[bi] + bpos[bi]] = bvec[bi].to(device=h.device, dtype=h.dtype)
            return ch
        hs = []
        if layer == 0:
            hs.append(blocks[0].register_forward_pre_hook(lambda m, a, kw: ((rep(a[0]), *a[1:]), kw) if a else (a, {**kw, "hidden_states": rep(kw["hidden_states"])}), with_kwargs=True))
        else:
            hs.append(blocks[layer - 1].register_forward_hook(lambda m, a, o: rep(o)))
        try:
            with torch.no_grad():
                lg = model(input_ids=ids, attention_mask=mask, position_ids=pos_ids, use_cache=False).logits
        finally:
            for h in hs:
                h.remove()
        logits_out.append(lg[:, -1])
    return torch.cat(logits_out, dim=0)

# Build 40 prompts from swap20 (20 A, 20 B)
prompts_a = [prefix[qa.category] + qa.prompt for qa, _, _, _ in swap20]
prompts_b = [prefix[qb.category] + qb.prompt for _, qb, _, _ in swap20]
pos_a = [phrase_end(lm, p, qa.phrase) for (qa, _, _, _), p in zip(swap20, prompts_a)]
pos_b = [phrase_end(lm, p, qb.phrase) for (_, qb, _, _), p in zip(swap20, prompts_b)]

t1 = time.perf_counter()
va = batched_capture_at(prompts_a, pos_a)  # [L, 20, d]
vb = batched_capture_at(prompts_b, pos_b)  # [L, 20, d]
print(f"Captured swap20 (40 prompts) in {time.perf_counter()-t1:.1f}s", flush=True)

aa = [first_tokens(lm, na.answers) for _, _, na, _ in swap20]
ab = [first_tokens(lm, nb.answers) for _, _, _, nb in swap20]
fa = [first_tokens(lm, na.facts) for _, _, na, _ in swap20]
fb = [first_tokens(lm, nb.facts) for _, _, _, nb in swap20]

# Check exact 4/20 pairs that moved at L08, L12, L16, L20, plus unrelated C control at L12, L16!
perm_c = [(i + 5) % 20 for i in range(20)]  # distinct item in swap20 (could be same/diff cat; let's also find diff-cat C)
diff_c = []
for i in range(20):
    j = next((k for k in range(20) if swap20[k][0].category != swap20[i][0].category), (i+1)%20)
    diff_c.append(j)

print("\n=== Single-pos swap detail on Claude's swap20 ===")
for l in [8, 12, 16, 20]:
    lg_b = batched_replace(prompts_a, l, pos_a, [vb[l, i] for i in range(20)])
    tops = lg_b.argmax(-1).tolist()
    moved = [i for i in range(20) if tops[i] in ab[i]]
    kept = [i for i in range(20) if tops[i] in aa[i]]
    broken = [i for i in range(20) if i not in moved and i not in kept]
    print(f"L{l:02d} B->A: movedB={len(moved)}/20 {moved} | keptA={len(kept)}/20 | other={len(broken)}/20")
    for idx in moved + broken:
        tag = "MOVED_B" if idx in moved else "OTHER  "
        qa, qb = swap20[idx][0], swap20[idx][1]
        print(f"   {tag} idx={idx:2d} cat={qa.category:22s} endA={tok.decode([tok(prompts_a[idx], add_special_tokens=False).input_ids[pos_a[idx]]])!r:10s} pred={tok.decode([tops[idx]])!r} (wantB={swap20[idx][3].answers[:1]})")
    if l in (12, 16):
        lg_c = batched_replace(prompts_a, l, pos_a, [vb[l, diff_c[i]] for i in range(20)])
        tc = lg_c.argmax(-1).tolist()
        ck = sum(1 for i in range(20) if tc[i] in aa[i])
        cm = sum(1 for i in range(20) if tc[i] in ab[i])
        cb = 20 - ck - cm
        print(f"   L{l:02d} C(diff-cat)->A: keptA={ck}/20 movedB={cm}/20 broke={cb}/20")

# Q2: Zero-fitting vocab readouts on all 40 prompts (va + vb combined)
print("\n=== Zero-fitting vocab readouts on 40 swap20 prompts (Found top-3, partner not above, no control thresh) ===")
v_all = torch.cat([va, vb], dim=1)  # [L, 40, d]
f_all = fa + fb
p_all = fb + fa
W_U = model.lm_head.weight.detach().float()  # [vocab, d]
W_U_norm = W_U / W_U.norm(dim=-1, keepdim=True).clamp(min=1e-8)

def score_logits_table(logits_40):
    # logits_40: [40, vocab]
    top3_hits, top1_hits, med_ranks = 0, 0, []
    for i in range(40):
        lg = logits_40[i]
        t3 = lg.topk(3).indices.tolist()
        ft, pt = f_all[i], p_all[i]
        best_f = max(float(lg[t]) for t in ft)
        best_p = max(float(lg[t]) for t in pt)
        rk = int((lg > best_f).sum())
        med_ranks.append(rk)
        # "first token of fact is in top-3 AND partner does not rank above it"
        # Wait: find rank of fact in top3 vs partner
        f_ranks = [k for k, t in enumerate(t3) if t in ft]
        p_ranks = [k for k, t in enumerate(t3) if t in pt]
        ok = bool(f_ranks) and (not p_ranks or min(f_ranks) < min(p_ranks))
        top3_hits += int(ok)
        top1_hits += int(t3[0] in ft)
    return top3_hits, top1_hits, sorted(med_ranks)[20]

for l in [0, 4, 8, 12, 16, 20, 24, 28]:
    vl = v_all[l].float()
    with torch.no_grad():
        raw_lg = torch.stack([read_out(lm, vl[i]).float() for i in range(40)])
        centered_v = vl - vl.mean(dim=0, keepdim=True)
        cen_norm_lg = torch.stack([read_out(lm, centered_v[i]).float() for i in range(40)])
        cen_nonorm_lg = centered_v @ W_U.T
        raw_nonorm_lg = vl @ W_U.T
        cos_cen_lg = (centered_v / centered_v.norm(dim=-1, keepdim=True).clamp(min=1e-8)) @ W_U_norm.T
    print(f"L{l:02d} | raw_norm: {score_logits_table(raw_lg)} | cen_norm: {score_logits_table(cen_norm_lg)} | cen_rawdot: {score_logits_table(cen_nonorm_lg)} | cen_cos: {score_logits_table(cos_cen_lg)} | rawdot: {score_logits_table(raw_nonorm_lg)}")

# Also print top5 tokens of cen_norm and cen_rawdot on item 0, 1, 2 at L16 and L24
for l in [16, 24]:
    vl = v_all[l].float()
    cv = vl - vl.mean(dim=0, keepdim=True)
    with torch.no_grad():
        cn = torch.stack([read_out(lm, cv[i]).float() for i in range(4)])
        cr = cv[:4] @ W_U.T
    print(f"Sample top5 at L{l:02d}:")
    for i in range(4):
        q = swap20[i][0]
        t_cn = [tok.decode([x]) for x in cn[i].topk(5).indices.tolist()]
        t_cr = [tok.decode([x]) for x in cr[i].topk(5).indices.tolist()]
        print(f"  item{i} fact={q.fact!r} (e1-phrase={q.phrase!r}): cen_norm={t_cn} | cen_rawdot={t_cr}")

# S1 Patchscopes tests on the 40 items!
# Check tokenization of two generic identity prompts
for name, tmpl in [
    ("arrow_x", "cat -> cat\nseven -> seven\ngreen -> green\n? ->"),
    ("colon_x", "cat: cat\nseven: seven\ngreen: green\nX:"),
]:
    ids = tok(tmpl, add_special_tokens=False).input_ids
    toks = [(idx, tok.decode([tid])) for idx, tid in enumerate(ids)]
    print(f"Template {name!r}: {toks}")

# Target placeholder positions:
# Look for '?' or 'X' token index dynamically
def find_placeholder(tmpl, ch):
    ids = tok(tmpl, add_special_tokens=False).input_ids
    matches = [i for i, tid in enumerate(ids) if ch in tok.decode([tid])]
    return matches[-1]

t_arrow = "cat -> cat\nseven -> seven\ngreen -> green\n? ->"
p_arrow = find_placeholder(t_arrow, "?")
t_colon = "cat: cat\nseven: seven\ngreen: green\nX:"
p_colon = find_placeholder(t_colon, "X")

# Run Patchscopes: test source layers [8, 12, 16, 20, 24, 27] inserted at:
# (a) SAME layer l, (b) FIXED layer 0, (c) FIXED layer 4
print("\n=== S1 Patchscopes tests (40 items from swap20) ===")
for tname, tmpl, ph_pos in [("arrow_?", t_arrow, p_arrow), ("colon_X", t_colon, p_colon)]:
    for mode in ["same", "L00", "L04"]:
        for src_l in [8, 12, 16, 20, 24]:
            ins_l = src_l if mode == "same" else int(mode[1:])
            if ins_l > src_l and mode != "same":
                continue
            lg = batched_replace([tmpl] * 40, ins_l, [ph_pos] * 40, [v_all[src_l, i] for i in range(40)])
            pr = torch.softmax(lg.float(), -1)
            # Also check random direction control (mean of 1 seed)
            gen = torch.Generator().manual_seed(123)
            rvecs = [random_direction_like(v_all[src_l, i], gen) for i in range(40)]
            lg_r = batched_replace([tmpl] * 40, ins_l, [ph_pos] * 40, rvecs)
            pr_r = torch.softmax(lg_r.float(), -1)
            # Check raw fact top3, partner rank, and ctrl top3 + clearing ctrl
            raw_t3, clear_t3, ctrl_r_t3, med_rk = 0, 0, 0, []
            ctrl_maxp = [float(pr_r[i].max()) for i in range(40)]  # or prob of fact on ctrl? Spec: word's prob clears ctrl level!
            # Wait: let's measure BOTH: (1) fact_hits on random ctrl, (2) real fact top3 > mean_ctrl_fact_prob or > ctrl_95
            ctrl_f_probs = [max(float(pr_r[i, t]) for t in f_all[i]) for i in range(40)]
            ctrl_thresh = sorted(ctrl_f_probs)[int(0.95 * 40)]  # rough 95% ctrl level for diagnostic
            sample_top = []
            for i in range(40):
                t3 = lg[i].topk(3).indices.tolist()
                ft, pt = f_all[i], p_all[i]
                best_f = max(float(lg[i, t]) for t in ft)
                med_rk.append(int((lg[i] > best_f).sum()))
                f_ranks = [k for k, t in enumerate(t3) if t in ft]
                p_ranks = [k for k, t in enumerate(t3) if t in pt]
                ok = bool(f_ranks) and (not p_ranks or min(f_ranks) < min(p_ranks))
                raw_t3 += int(ok)
                if ok and max(float(pr[i, t]) for t in ft) > ctrl_thresh:
                    clear_t3 += 1
                tr3 = lg_r[i].topk(3).indices.tolist()
                if any(t in ft for t in tr3):
                    ctrl_r_t3 += 1
                if i < 3:
                    sample_top.append((swap20[i][0].fact, [tok.decode([x]) for x in t3]))
            print(f"{tname} ins={mode:4s} src=L{src_l:02d}: top3={raw_t3:2d}/40 clear95={clear_t3:2d}/40 rand_top3={ctrl_r_t3:2d}/40 med_rk={sorted(med_rk)[20]:6d} | ex0={sample_top[0]}")
