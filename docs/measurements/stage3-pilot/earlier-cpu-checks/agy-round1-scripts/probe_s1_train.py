import pickle, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from neuralese import pins, fetch
from neuralese.thoughts.model import LoadedModel, _blocks
from neuralese.thoughts.filters import first_tokens
from neuralese.scoring.controls import random_direction_like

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
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
lm = LoadedModel(model, tok, model_id, rev, "float32", "cpu")
blocks = _blocks(model)

v_all = torch.cat([va, vb], dim=1)  # [L, 40, d]
fa = [first_tokens(lm, na.facts) for _, _, na, _ in swap20]
fb = [first_tokens(lm, nb.facts) for _, _, _, nb in swap20]
aa = [first_tokens(lm, na.answers) for _, _, na, _ in swap20]
ab = [first_tokens(lm, nb.answers) for _, _, _, nb in swap20]
f_all = fa + fb
p_all = fb + fa
a_all = aa + ab
qs_all = [x[0] for x in swap20] + [x[1] for x in swap20]
pr_all = prompts_a + prompts_b
pos_all = pos_a + pos_b
end_tids = [tok(pr_all[i], add_special_tokens=False).input_ids[pos_all[i]] for i in range(40)]
e1_hit_group = {2, 11, 14, 19, 22, 31, 34, 39}

# Phrase tokens (excluding template boilerplate words) to see if S1 outputs e1 instead of e2!
phrase_toks = []
for i in range(40):
    phr_ids = tok(" " + qs_all[i].phrase, add_special_tokens=False).input_ids + tok(qs_all[i].phrase, add_special_tokens=False).input_ids
    phrase_toks.append(set(phr_ids))

tmpl = "cat -> cat\nseven -> seven\ngreen -> green\n? ->"
t_ids = tok(tmpl, return_tensors="pt")["input_ids"]
ph_pos = [i for i, tid in enumerate(t_ids[0].tolist()) if "?" in tok.decode([tid])][-1]
print(f"Template tokens: {[(i, tok.decode([x])) for i, x in enumerate(t_ids[0].tolist())]}, ph_pos={ph_pos}", flush=True)

def run_patchscope(ins_layer, vec_tensor_40):
    t0 = time.perf_counter()
    ids = t_ids.repeat(40, 1)
    mask = torch.ones_like(ids)
    pos_ids = (mask.cumsum(-1) - 1)
    def rep(h):
        ch = h.clone()
        ch[:, ph_pos, :] = vec_tensor_40.to(device=h.device, dtype=h.dtype)
        return ch
    hs = []
    if ins_layer == 0:
        hs.append(blocks[0].register_forward_pre_hook(lambda m, a, kw: ((rep(a[0]), *a[1:]), kw) if a else (a, {**kw, "hidden_states": rep(kw["hidden_states"])}), with_kwargs=True))
    else:
        hs.append(blocks[ins_layer - 1].register_forward_hook(lambda m, a, o: rep(o)))
    try:
        with torch.no_grad():
            lg = model(input_ids=ids, attention_mask=mask, position_ids=pos_ids, use_cache=False).logits[:, -1]
    finally:
        for h in hs:
            h.remove()
    print(f"  ran ins=L{ins_layer:02d} in {time.perf_counter()-t0:.1f}s", flush=True)
    return lg.float()

def summarize(tag, lg, ctrl_lg=None):
    pr = torch.softmax(lg, -1)
    f3_all, f3_e1end, f3_tmpl, f1_all, end_copy, phr_copy, ans3, rks = 0, 0, 0, 0, 0, 0, 0, []
    ctrl_p_thresh = 0.0
    if ctrl_lg is not None:
        cpr = torch.softmax(ctrl_lg, -1)
        ctrl_fprobs = [max(float(cpr[i, t]) for t in f_all[i]) for i in range(40)]
        ctrl_p_thresh = max(ctrl_fprobs)
        print(f"    ctrl max fact prob={ctrl_p_thresh:.5f}, mean={sum(ctrl_fprobs)/40:.5f}", flush=True)
    clear_all = 0
    for i in range(40):
        t3 = lg[i].topk(3).indices.tolist()
        ft, pt, at = f_all[i], p_all[i], a_all[i]
        bf = max(float(lg[i, t]) for t in ft)
        rks.append(int((lg[i] > bf).sum()))
        fr = [k for k, t in enumerate(t3) if t in ft]
        prk = [k for k, t in enumerate(t3) if t in pt]
        ok = bool(fr) and (not prk or min(fr) < min(prk))
        f3_all += int(ok)
        if i in e1_hit_group:
            f3_e1end += int(ok)
        else:
            f3_tmpl += int(ok)
        if ok and ctrl_lg is not None and max(float(pr[i, t]) for t in ft) > ctrl_p_thresh:
            clear_all += 1
        f1_all += int(t3[0] in ft)
        end_copy += int(end_tids[i] in t3)
        phr_copy += int(any(t in phrase_toks[i] for t in t3))
        ans3 += int(any(t in at for t in t3))
    print(f"{tag:22s}: fact3={f3_all:2d}/40 (e1end={f3_e1end}/8 tmpl={f3_tmpl}/32) fact1={f1_all:2d}/40 clear_maxctrl={clear_all:2d}/40 med_rk={sorted(rks)[20]:5d} | copy_end={end_copy:2d}/40 in_phrase={phr_copy:2d}/40 ans3={ans3:2d}/40", flush=True)
    for i in [0, 1, 2, 4, 14]:
        t5 = [(tok.decode([x]), round(float(pr[i, x]), 3)) for x in lg[i].topk(5).indices.tolist()]
        print(f"    ex{i:2d} fact={qs_all[i].fact!r:20s} end={tok.decode([end_tids[i]])!r:10s} top5={t5}", flush=True)

gen = torch.Generator().manual_seed(0)
rand16 = random_direction_like(v_all[16], generator=gen)
lg_rand16_same = run_patchscope(16, rand16)
lg_rand16_l01 = run_patchscope(1, rand16)

for src_l in [8, 12, 16, 20]:
    lg_same = run_patchscope(src_l, v_all[src_l])
    summarize(f"same L{src_l:02d}", lg_same, lg_rand16_same if src_l == 16 else None)

lg_l01_16 = run_patchscope(1, v_all[16])
summarize("ins=L01 src=L16", lg_l01_16, lg_rand16_l01)
