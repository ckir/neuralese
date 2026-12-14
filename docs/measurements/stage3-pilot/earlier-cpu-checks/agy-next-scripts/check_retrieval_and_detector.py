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

def get_str_vecs(strs):
    enc = tok(strs, padding=True, padding_side="left", return_tensors="pt")
    pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    vecs = [None] * L
    hs = [blocks[0].register_forward_pre_hook(
        lambda mod, a, kw: vecs.__setitem__(0, (a[0] if a else kw["hidden_states"])[:, -1].detach().cpu()), with_kwargs=True)]
    for j, blk in enumerate(blocks):
        hs.append(blk.register_forward_hook(lambda mod, a, o, j=j: vecs.__setitem__(j + 1, o[:, -1].detach().cpu())))
    try:
        with torch.no_grad():
            lm.model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], position_ids=pos, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    return torch.stack(vecs)  # [L, N, D]

e1_vecs = get_str_vecs([c["e1_str"] for c in caps])
f_vecs = get_str_vecs([c["fact_str"] for c in caps])
a_vecs = get_str_vecs([c["ans_str"] for c in caps])
print(f"Captured e1/f/a standalone vecs in {time.time()-t0:.1f}s", flush=True)

bycat = defaultdict(list)
for i, c in enumerate(caps):
    bycat[c["cat"]].append(i)

two_idx = [i for i, c in enumerate(caps) if c["kind"] == "template"]  # 16 items: 8 pbc, 8 uhc
e1_idx = [i for i, c in enumerate(caps) if c["kind"] == "e1"]         # 8 items

def norm(t):
    return t / t.norm(dim=-1, keepdim=True).clamp_min(1e-8)

def score_against(V, E, same_cat_only=False):
    # V: [N, D], E: [N, D]
    Vn, En = norm(V), norm(E)
    sim = Vn @ En.T
    top1_all = int((sim.argmax(-1) == torch.arange(N)).sum())
    pw_all = sum(1 for i in range(N) if sim[i, i] > sim[i, partner[i]])
    # two-cats: within own category (8 choices each)
    top1_two_within = 0
    pw_two = 0
    for i in two_idx:
        cands = bycat[caps[i]["cat"]]
        best = max(cands, key=lambda j: float(sim[i, j]))
        if best == i:
            top1_two_within += 1
        if sim[i, i] > sim[i, partner[i]]:
            pw_two += 1
    top1_e1 = sum(1 for i in e1_idx if int(sim[i].argmax()) == i)
    pw_e1 = sum(1 for i in e1_idx if sim[i, i] > sim[i, partner[i]])
    return top1_all, pw_all, top1_two_within, pw_two, top1_e1, pw_e1

print("\n== STANDALONE CONTROL: e1_vecs matching f_vecs (L00/L12/L16/L24) ==", flush=True)
for l in [0, 12, 16, 24]:
    for mode, E1, E2 in (("raw", e1_vecs[l], f_vecs[l]), ("cen", e1_vecs[l] - e1_vecs[l].mean(0), f_vecs[l] - f_vecs[l].mean(0))):
        t1, pw, tw1, tpw, e11, epw = score_against(E1, E2)
        print(f"L{l:02d} {mode}: all={t1}/24 pw={pw}/24 | two_within={tw1}/16 two_pw={tpw}/16 | e1_kind={e11}/8 pw={epw}/8", flush=True)

print("\n== CATCEN SITE VS STANDALONE TARGETS (E_centered across 24 candidates) ==", flush=True)
for pk in ("e1_end", "pe", "pe+1", "last"):
    for l in [0, 8, 12, 16, 20, 22, 24, 28]:
        X = torch.stack([c["site_vecs"][pk][l] for c in caps])
        Mi = torch.empty_like(X)
        for i in range(N):
            same = [j for j in bycat[caps[i]["cat"]] if caps[j]["k"] != caps[i]["k"]]
            Mi[i] = X[same].mean(0) if len(same) >= 4 else X[[j for j in range(N) if caps[j]["k"] != caps[i]["k"]]].mean(0)
        V = X - Mi
        f_c = f_vecs[l] - f_vecs[l].mean(0)
        e1_c = e1_vecs[l] - e1_vecs[l].mean(0)
        a_c = a_vecs[l] - a_vecs[l].mean(0)
        rf = score_against(V, f_vecs[l])
        cf = score_against(V, f_c)
        ce1 = score_against(V, e1_c)
        ca = score_against(V, a_c)
        if l in (12, 16, 22, 24) or (pk == "pe" and l in (0, 8, 20, 28)):
            print(
                f"{pk:6s} L{l:02d} | f_raw: all={rf[0]:2d}/24 pw={rf[1]:2d} two_in={rf[2]:2d}/16(pw={rf[3]:2d}) e1={rf[4]}/8(pw={rf[5]})"
                f" | f_cen: all={cf[0]:2d} pw={cf[1]:2d} two_in={cf[2]:2d}(pw={cf[3]:2d}) e1={cf[4]}(pw={cf[5]})"
                f" | e1_cen: two_in={ce1[2]:2d}(pw={ce1[3]:2d}) | a_cen: two_in={ca[2]:2d}(pw={ca[3]:2d})",
                flush=True,
            )

print("\n== LOO RIDGE LINEAR MAP (cen(site) -> f_vecs[l] or f_vecs_final -> lm_head) ==", flush=True)
lm_head_w = lm.model.lm_head.weight.detach().float().cpu()  # [vocab, D]
final_norm = lm.model.model.norm
for pk in ("e1_end", "pe", "last"):
    for l in [12, 16, 22, 24]:
        X = torch.stack([c["site_vecs"][pk][l] for c in caps])
        Mi = torch.empty_like(X)
        for i in range(N):
            same = [j for j in bycat[caps[i]["cat"]] if caps[j]["k"] != caps[i]["k"]]
            Mi[i] = X[same].mean(0) if len(same) >= 4 else X[[j for j in range(N) if caps[j]["k"] != caps[i]["k"]]].mean(0)
        V = X - Mi
        # Target 1: f_vecs[l] (leave-pair-out fold: exclude partner k from training fit!)
        # Target 2: f_vecs[-1] mapped through lm_head (no, use f_vecs[l] for cosine LOO, and f_vecs[28] or read_out? No, map V -> lm_head space via ridge to f_vecs[28] raw!)
        for lam in (100.0, 1000.0):
            # LPO cosine match to f_vecs[l]
            preds_f = torch.empty_like(V)
            preds_final = torch.empty_like(V)
            Yf_raw = f_vecs[l]
            Yf_end = f_vecs[-1]
            for k in range(12):
                tr = [j for j in range(N) if caps[j]["k"] != k]
                te = [j for j in range(N) if caps[j]["k"] == k]
                Xtr = V[tr]
                # primal ridge: W = (Xtr^T Xtr + lam I)^{-1} Xtr^T Ytr = Xtr^T (Xtr Xtr^T + lam I)^{-1} Ytr (dual!)
                Kmat = Xtr @ Xtr.T + lam * torch.eye(len(tr))
                alpha_f = torch.linalg.solve(Kmat, Yf_raw[tr] - Yf_raw[tr].mean(0))
                preds_f[te] = V[te] @ (Xtr.T @ alpha_f)
                alpha_end = torch.linalg.solve(Kmat, Yf_end[tr])
                preds_final[te] = V[te] @ (Xtr.T @ alpha_end)
            sc = score_against(preds_f, Yf_raw - Yf_raw.mean(0))
            # Also check read_out of preds_final (vocab top3 fact vs ans)
            logits = M.read_out(lm, preds_final).float()
            top3 = logits.topk(3, dim=-1).indices.tolist()
            f_hit = sum(1 for i in range(N) if any(t in caps[i]["fact_toks"] for t in top3[i]))
            a_hit = sum(1 for i in range(N) if any(t in caps[i]["ans_toks"] for t in top3[i]))
            print(f"LPO-Ridge {pk:6s} L{l:02d} lam={lam:5.0f}: f_match two_in={sc[2]:2d}/16(pw={sc[3]:2d}) e1={sc[4]}/8(pw={sc[5]}) | read_out(to f_end): f3={f_hit}/24 a3={a_hit}/24", flush=True)
