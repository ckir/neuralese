import pickle, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from neuralese import pins, fetch
from neuralese.thoughts.model import LoadedModel, _blocks, read_out
from neuralese.thoughts.positions import phrase_end
from neuralese.thoughts.filters import first_tokens

torch.set_num_threads(4)
d = pickle.load(open("/tmp/agy-neuralese-stage3/train_only.pkl", "rb"))
prefix, swap20 = d["prefix"], d["swap20"]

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

prompts_a = [prefix[qa.category] + qa.prompt for qa, _, _, _ in swap20]
prompts_b = [prefix[qb.category] + qb.prompt for _, qb, _, _ in swap20]
pos_a = [phrase_end(lm, p, qa.phrase) for (qa, _, _, _), p in zip(swap20, prompts_a)]
pos_b = [phrase_end(lm, p, qb.phrase) for (_, qb, _, _), p in zip(swap20, prompts_b)]

def batched_capture_at(prompts, positions, tag):
    out_vecs = []
    for s in range(0, len(prompts), 10):
        t0 = time.perf_counter()
        bp, bpos = prompts[s:s+10], positions[s:s+10]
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
        stacked = torch.stack(cap)
        for bi in range(len(bp)):
            off = int(mask.shape[1] - int(mask[bi].sum()))
            out_vecs.append(stacked[:, bi, off + bpos[bi], :])
        print(f"captured {tag} {s+len(bp)}/{len(prompts)} in {time.perf_counter()-t0:.1f}s", flush=True)
    return torch.stack(out_vecs, dim=1)  # [L, N, d]

va = batched_capture_at(prompts_a, pos_a, "A")
vb = batched_capture_at(prompts_b, pos_b, "B")
torch.save({"va": va, "vb": vb, "pos_a": pos_a, "pos_b": pos_b, "prompts_a": prompts_a, "prompts_b": prompts_b}, "/tmp/agy-neuralese-stage3/swap20_vecs.pt")
print("Saved swap20_vecs.pt", flush=True)

aa = [first_tokens(lm, na.answers) for _, _, na, _ in swap20]
ab = [first_tokens(lm, nb.answers) for _, _, _, nb in swap20]
fa = [first_tokens(lm, na.facts) for _, _, na, _ in swap20]
fb = [first_tokens(lm, nb.facts) for _, _, _, nb in swap20]

def batched_replace(prompts, layer, pos_list, vecs):
    logits_out = []
    for s in range(0, len(prompts), 10):
        t0 = time.perf_counter()
        bp, bpos, bvec = prompts[s:s+10], pos_list[s:s+10], vecs[s:s+10]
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
        print(f"replaced L{layer:02d} {s+len(bp)}/{len(prompts)} in {time.perf_counter()-t0:.1f}s", flush=True)
    return torch.cat(logits_out, dim=0)

diff_c = [next((k for k in range(20) if swap20[k][0].category != swap20[i][0].category), (i+1)%20) for i in range(20)]
for l in [12, 16]:
    lg_b = batched_replace(prompts_a, l, pos_a, [vb[l, i] for i in range(20)])
    tops = lg_b.argmax(-1).tolist()
    moved = [i for i in range(20) if tops[i] in ab[i]]
    kept = [i for i in range(20) if tops[i] in aa[i]]
    other = [i for i in range(20) if i not in moved and i not in kept]
    print(f"L{l:02d} B->A: movedB={len(moved)}/20 {moved} | keptA={len(kept)}/20 | other={len(other)}/20 {other}", flush=True)
    for idx in moved + other:
        tag = "MOVED_B" if idx in moved else "OTHER  "
        qa = swap20[idx][0]
        ea = tok.decode([tok(prompts_a[idx], add_special_tokens=False).input_ids[pos_a[idx]]])
        print(f"   {tag} idx={idx:2d} cat={qa.category:22s} endA={ea!r:10s} pred={tok.decode([tops[idx]])!r} wantB={swap20[idx][3].answers[:1]}", flush=True)
    if l == 12:
        lg_c = batched_replace(prompts_a, l, pos_a, [vb[l, diff_c[i]] for i in range(20)])
        tc = lg_c.argmax(-1).tolist()
        print(f"L{l:02d} C(diff-cat)->A: movedB={sum(tc[i] in ab[i] for i in range(20))}/20 keptA={sum(tc[i] in aa[i] for i in range(20))}/20", flush=True)

# Q2: Zero-fitting vocab readouts on all 40 prompts
v_all = torch.cat([va, vb], dim=1)
f_all = fa + fb
p_all = fb + fa
W_U = model.lm_head.weight.detach().float()
W_U_norm = W_U / W_U.norm(dim=-1, keepdim=True).clamp(min=1e-8)

def score_lg(lg40):
    t3h, t1h, rks = 0, 0, []
    for i in range(40):
        lg = lg40[i]
        t3 = lg.topk(3).indices.tolist()
        ft, pt = f_all[i], p_all[i]
        bf = max(float(lg[t]) for t in ft)
        rks.append(int((lg > bf).sum()))
        fr = [k for k, t in enumerate(t3) if t in ft]
        pr = [k for k, t in enumerate(t3) if t in pt]
        t3h += int(bool(fr) and (not pr or min(fr) < min(pr)))
        t1h += int(t3[0] in ft)
    return f"{t3h}/40(t1={t1h},med={sorted(rks)[20]})"

print("\n=== Zero-fitting vocab readouts on swap20 (40 items) ===", flush=True)
for l in [0, 4, 8, 12, 16, 20, 24, 28]:
    vl = v_all[l].float()
    cv = vl - vl.mean(dim=0, keepdim=True)
    with torch.no_grad():
        raw_lg = torch.stack([read_out(lm, vl[i]).float() for i in range(40)])
        cen_norm = torch.stack([read_out(lm, cv[i]).float() for i in range(40)])
        cen_dot = cv @ W_U.T
        cen_cos = (cv / cv.norm(dim=-1, keepdim=True).clamp(min=1e-8)) @ W_U_norm.T
        raw_cos = (vl / vl.norm(dim=-1, keepdim=True).clamp(min=1e-8)) @ W_U_norm.T
    print(f"L{l:02d} | raw={score_lg(raw_lg)} | cen_norm={score_lg(cen_norm)} | cen_dot={score_lg(cen_dot)} | cen_cos={score_lg(cen_cos)} | raw_cos={score_lg(raw_cos)}", flush=True)
