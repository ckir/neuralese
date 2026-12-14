import os, time
os.environ["OMP_NUM_THREADS"] = "4"
import torch
torch.set_num_threads(4)

from collections import defaultdict
from transformers import AutoModelForCausalLM, AutoTokenizer
from neuralese import fetch, pins
from neuralese.thoughts import model as M

t0 = time.time()
d = torch.load("/tmp/agy-neuralese-stage3-next/sites_24.pt", weights_only=False)
caps, partner = d["caps"], d["partner"]
N = len(caps)

mid, rev = pins.MODELS["qwen"]
cache = fetch.cache_dir() / "models"
model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.float32, cache_dir=cache, local_files_only=True)
tok = AutoTokenizer.from_pretrained(mid, revision=rev, cache_dir=cache, local_files_only=True)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model.eval()
lm = M.LoadedModel(model, tok, mid, rev, "float32", "cpu")
L = M.n_layers(lm)
blocks = M._blocks(lm.model)
print(f"Loaded in {time.time()-t0:.1f}s", flush=True)

# 1. Option (c) zero-parameter entity-vector retrieval across all 24 items & 5 sites
fact_strs = [c["fact_str"] for c in caps]
enc_f = tok(fact_strs, padding=True, padding_side="left", return_tensors="pt")
f_pos = (enc_f["attention_mask"].cumsum(-1) - 1).clamp(min=0)
f_vecs = [None] * L
hs = [blocks[0].register_forward_pre_hook(
    lambda mod, a, kw: f_vecs.__setitem__(0, (a[0] if a else kw["hidden_states"])[:, -1].detach().cpu()), with_kwargs=True)]
for j, blk in enumerate(blocks):
    hs.append(blk.register_forward_hook(lambda mod, a, o, j=j: f_vecs.__setitem__(j + 1, o[:, -1].detach().cpu())))
try:
    with torch.no_grad():
        lm.model.model(input_ids=enc_f["input_ids"], attention_mask=enc_f["attention_mask"], position_ids=f_pos, use_cache=False)
finally:
    for h in hs:
        h.remove()

bycat = defaultdict(list)
for i, c in enumerate(caps):
    bycat[c["cat"]].append(i)

print("\n== ENTITY-VECTOR COSINE RETRIEVAL (24 candidates, chance 1/24=0.04; partner_win chance 0.50) ==", flush=True)
for pk in ("e1_end", "pe", "pe+1", "last-1", "last"):
    row_str = []
    for l in [0, 8, 12, 16, 20, 22, 24, 28]:
        X = torch.stack([c["site_vecs"][pk][l] for c in caps])
        Mi = torch.empty_like(X)
        for i in range(N):
            same = [j for j in bycat[caps[i]["cat"]] if caps[j]["k"] != caps[i]["k"]]
            Mi[i] = X[same].mean(0) if len(same) >= 4 else X[[j for j in range(N) if caps[j]["k"] != caps[i]["k"]]].mean(0)
        E = f_vecs[l]
        En = E / E.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        hit_r = hit_c = None
        for mode, V in (("raw", X), ("cen", X - Mi)):
            Vn = V / V.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            sim = Vn @ En.T
            top1 = int((sim.argmax(-1) == torch.arange(N)).sum())
            p_win = sum(1 for i in range(N) if sim[i, i] > sim[i, partner[i]])
            if mode == "raw":
                hit_r = (top1, p_win)
            else:
                hit_c = (top1, p_win)
        row_str.append(f"L{l:02d}:r{hit_r[0]}/c{hit_c[0]}(pw:{hit_r[1]}/{hit_c[1]})")
    print(f"{pk:6s}: " + " | ".join(row_str), flush=True)

# 2. iso-self (pa: vs pa+1:) & single_e1 on 6 items (3 template, 3 e1)
sub_idx = [0, 2, 8, 16, 18, 20]

def run_batched(i_a, rows):
    A = caps[i_a]
    S = len(A["ids"])
    R = len(rows)
    ids = A["ids"][None].repeat(R, 1)
    causal = torch.ones(S, S, dtype=torch.bool).tril()
    rep_layer = torch.tensor([r[1] for r in rows])

    def masks_for(block_j):
        m = causal[None, None].repeat(R, 1, 1, 1)
        for r, row in enumerate(rows):
            _, l, _, iso_from, iso_to_start, iso_to_end = row
            if iso_from is not None and block_j >= l:
                m[r, 0, iso_from:, iso_to_start:iso_to_end] = False
        return m

    def replace(hidden, layer):
        rr = (rep_layer == layer).nonzero().flatten().tolist()
        if not rr:
            return None
        h = hidden.clone()
        for r in rr:
            for pos, v in rows[r][2].items():
                h[r, pos] = v
        return h

    use_mask = any(r[3] is not None for r in rows)
    handles = [blocks[0].register_forward_pre_hook(
        lambda mod, a, kw: (None if (h := replace(a[0] if a else kw["hidden_states"], 0)) is None
                            else ((h, *a[1:]), kw) if a else (a, {**kw, "hidden_states": h})), with_kwargs=True)]
    for j, blk in enumerate(blocks):
        handles.append(blk.register_forward_hook(lambda mod, a, o, j=j: replace(o, j + 1)))
        if use_mask:
            handles.append(blk.self_attn.register_forward_pre_hook(
                lambda mod, a, kw, j=j: (a, {**kw, "attention_mask": masks_for(j)}), with_kwargs=True))
    try:
        with torch.no_grad():
            h = lm.model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
            logits = lm.model.lm_head(h).float()
    finally:
        for hd in handles:
            hd.remove()
    return logits.argmax(-1).tolist()

print("\n== ISO-SELF (pa: vs pa+1:) & SINGLE_E1 ON 6 ITEMS (3 template, 3 e1) ==", flush=True)
stats = defaultdict(lambda: [0, 0])
for i_a in sub_idx:
    i_b = partner[i_a]
    A, B = caps[i_a], caps[i_b]
    pa, qs_a = A["pe"], A["qstart"]
    rows = []
    for l in [0, 12, 22]:
        va = A["site_vecs"]["pe"][l]
        rows.append((f"iso_self_pa_{A['kind']}", l, {pa: va}, pa, qs_a, pa))
        rows.append((f"iso_self_tail_{A['kind']}", l, {pa: va}, pa + 1, qs_a, pa))
    rows.append((f"single_e1_{A['kind']}", 12, {A["e1_end"]: B["site_vecs"]["e1_end"][12]}, None, 0, 0))
    t_sw = time.time()
    tops = run_batched(i_a, rows)
    for r, row in enumerate(rows):
        name, l = row[0], row[1]
        hit = (tops[r] in A["ans_toks"]) if "self" in name else (tops[r] in B["ans_toks"])
        stats[(name, l)][0] += int(hit)
        stats[(name, l)][1] += 1
    print(f"Done swap {i_a} ({A['kind']}, {time.time()-t_sw:.1f}s)", flush=True)

for l in [0, 12, 22]:
    print(f"L{l:02d}: " + " | ".join(f"{k}={v[0]}/{v[1]}" for (k, ll), v in sorted(stats.items()) if ll == l), flush=True)
