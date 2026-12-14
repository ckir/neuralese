import collections, pickle, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from neuralese import pins, fetch
from neuralese.thoughts.model import LoadedModel, _blocks, read_out
from neuralese.thoughts.filters import first_tokens

torch.set_num_threads(4)
d = pickle.load(open("/tmp/agy-neuralese-stage3/train_only.pkl", "rb"))
swap20 = d["swap20"]
vecs = torch.load("/tmp/agy-neuralese-stage3/swap20_vecs.pt", weights_only=True)
va, vb, pos_a, pos_b = vecs["va"], vecs["vb"], vecs["pos_a"], vecs["pos_b"]
prompts_a, prompts_b = vecs["prompts_a"], vecs["prompts_b"]

model_id, rev = pins.MODELS["qwen"]
mdir = fetch.cache_dir() / "models"
model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=torch.float32, cache_dir=mdir, local_files_only=True).eval()
tok = AutoTokenizer.from_pretrained(model_id, revision=rev, cache_dir=mdir, local_files_only=True)
lm = LoadedModel(model, tok, model_id, rev, "float32", "cpu")
blocks = _blocks(model)

v_all = torch.cat([va, vb], dim=1)  # [L, 40, d]
fa = [first_tokens(lm, na.facts) for _, _, na, _ in swap20]
fb = [first_tokens(lm, nb.facts) for _, _, _, nb in swap20]
f_all = fa + fb
p_all = fb + fa
qs_all = [x[0] for x in swap20] + [x[1] for x in swap20]
pr_all = prompts_a + prompts_b
pos_all = pos_a + pos_b
end_tids = [tok(pr_all[i], add_special_tokens=False).input_ids[pos_all[i]] for i in range(40)]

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

# Instant Q2 linear algebra readouts (<1s)
W_U = model.lm_head.weight.detach().float()
# Same-category centering (only for categories with >=2 items in these 40)
cats = [q.category for q in qs_all]
cat_groups = collections.defaultdict(list)
for i, c in enumerate(cats):
    cat_groups[c].append(i)

print("=== Instant Q2 variants on 40 train items ===")
for l in [8, 12, 16, 20, 24, 28]:
    vl = v_all[l].float()
    dv_prev = (v_all[l] - v_all[l-1]).float()
    dv_0 = (v_all[l] - v_all[0]).float()
    # Residual orthogonal to v_all[28] per-item or mean(v_all[28])
    u28 = v_all[28].float().mean(dim=0)
    u28 = u28 / u28.norm()
    v_orth28 = vl - (vl @ u28)[:, None] * u28[None, :]
    # Leave-one-out / group-mean centered within category (where count >= 2)
    v_catcen = vl.clone()
    for c, idxs in cat_groups.items():
        if len(idxs) >= 2:
            m = vl[idxs].mean(dim=0)
            v_catcen[idxs] = vl[idxs] - m
    with torch.no_grad():
        lg_prev = torch.stack([read_out(lm, dv_prev[i]).float() for i in range(40)])
        lg_0 = torch.stack([read_out(lm, dv_0[i]).float() for i in range(40)])
        lg_orth = torch.stack([read_out(lm, v_orth28[i]).float() for i in range(40)])
        lg_cat = torch.stack([read_out(lm, v_catcen[i]).float() for i in range(40)])
    print(f"L{l:02d} | dv_prev={score_lg(lg_prev)} | dv_0={score_lg(lg_0)} | orth28={score_lg(lg_orth)} | cat_cen={score_lg(lg_cat)}", flush=True)

# Extra Patchscopes tests (4 passes)
def run_ps(tmpl, ph_char, ins_l, vec40, label):
    t_ids = tok(tmpl, return_tensors="pt")["input_ids"]
    ph_pos = [i for i, tid in enumerate(t_ids[0].tolist()) if ph_char in tok.decode([tid])][-1]
    t0 = time.perf_counter()
    ids = t_ids.repeat(40, 1)
    mask = torch.ones_like(ids)
    pos_ids = (mask.cumsum(-1) - 1)
    def rep(h):
        ch = h.clone()
        ch[:, ph_pos, :] = vec40.to(device=h.device, dtype=h.dtype)
        return ch
    hs = []
    if ins_l == 0:
        hs.append(blocks[0].register_forward_pre_hook(lambda m, a, kw: ((rep(a[0]), *a[1:]), kw) if a else (a, {**kw, "hidden_states": rep(kw["hidden_states"])}), with_kwargs=True))
    else:
        hs.append(blocks[ins_l - 1].register_forward_hook(lambda m, a, o: rep(o)))
    try:
        with torch.no_grad():
            lg = model(input_ids=ids, attention_mask=mask, position_ids=pos_ids, use_cache=False).logits[:, -1].float()
    finally:
        for h in hs:
            h.remove()
    ec = sum(1 for i in range(40) if end_tids[i] in lg[i].topk(3).indices.tolist())
    ex14 = [tok.decode([x]) for x in lg[14].topk(4).indices.tolist()]
    print(f"{label:24s} ({time.perf_counter()-t0:.1f}s): {score_lg(lg)} | copy_end={ec}/40 | ex14={ex14}", flush=True)

run_ps("cat: cat\nseven: seven\ngreen: green\nX:", "X", 12, v_all[12], "colon_X same L12")
run_ps("cat: cat\nseven: seven\ngreen: green\nX:", "X", 1, v_all[16], "colon_X L01<-L16")
run_ps("cat -> cat\nseven -> seven\ngreen -> green\n? ->", "?", 1, v_all[24], "arrow_? L01<-L24")
run_ps("cat -> cat\nseven -> seven\ngreen -> green\n? ->", "?", 4, v_all[16], "arrow_? L04<-L16")
