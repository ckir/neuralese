import pickle
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from neuralese import pins, fetch
from neuralese.thoughts.model import LoadedModel, _blocks, _final_norm
from neuralese.thoughts.positions import phrase_end
from neuralese.thoughts.filters import first_tokens

torch.set_num_threads(4)

with open("/tmp/agy-neuralese-stage3/cache.pkl", "rb") as f:
    cache = pickle.load(f)

kept_pairs = cache["kept_pairs"]
prefixes = cache["prefixes"]
dev_pairs = [(qa, qb, na, nb) for qa, qb, na, nb in kept_pairs if qa.split == "development"]

# 6 diverse dev pairs (12 prompts) for 29-layer Found; 4 of them for Swapped!
chosen = []
for cat in ("person-birthcity-cntry", "univ-hqcity-cntry", "novel-author-birthcity", "capital-cntry-president", "mainchar-novel-author", "person-spouse-birthcntry"):
    matches = [p for p in dev_pairs if p[0].category == cat]
    if matches:
        chosen.append(matches[0])

t0 = time.perf_counter()
model_id, rev = pins.MODELS["qwen"]
mdir = fetch.cache_dir() / "models"
model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=torch.float32, cache_dir=mdir, local_files_only=True).eval()
tok = AutoTokenizer.from_pretrained(model_id, revision=rev, cache_dir=mdir, local_files_only=True)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
lm = LoadedModel(model, tok, model_id, rev, "float32", "cpu")
print(f"Loaded in {time.perf_counter() - t0:.1f}s")

prompts_a = [prefixes[qa.category] + qa.prompt for qa, _, _, _ in chosen]
prompts_b = [prefixes[qb.category] + qb.prompt for _, qb, _, _ in chosen]
pos_a = [phrase_end(lm, p, qa.phrase) for (qa, _, _, _), p in zip(chosen, prompts_a)]
pos_b = [phrase_end(lm, p, qb.phrase) for (_, qb, _, _), p in zip(chosen, prompts_b)]

def phrase_span(p_txt, phrase):
    idx = p_txt.lower().find(phrase.lower())
    enc = tok(p_txt, return_offsets_mapping=True, add_special_tokens=False)
    idxs = [k for k, (s, e) in enumerate(enc["offset_mapping"]) if e > idx and s < idx + len(phrase)]
    return idxs[0], idxs[-1]

span_a = [phrase_span(p, qa.phrase) for (qa, _, _, _), p in zip(chosen, prompts_a)]
span_b = [phrase_span(p, qb.phrase) for (_, qb, _, _), p in zip(chosen, prompts_b)]

def batched_capture(prompts):
    enc = tok(prompts, padding=True, padding_side="left", return_tensors="pt")
    ids, mask = enc["input_ids"], enc["attention_mask"]
    pos_ids = (mask.cumsum(-1) - 1).clamp(min=0)
    blocks = _blocks(model)
    cap = [None] * (len(blocks) + 1)
    hs = [blocks[0].register_forward_pre_hook(lambda m, a, kw: cap.__setitem__(0, (a[0] if a else kw["hidden_states"]).detach().clone()), with_kwargs=True)]
    for i, b in enumerate(blocks):
        hs.append(b.register_forward_hook(lambda m, a, o, idx=i: cap.__setitem__(idx + 1, o.detach().clone())))
    try:
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask, position_ids=pos_ids, use_cache=False).logits
    finally:
        for h in hs:
            h.remove()
    return torch.stack(cap), mask, logits[:, -1]

t1 = time.perf_counter()
# Run in batch of 6+6 (or only up to max seq len ~85)
va, ma, la = batched_capture(prompts_a)
vb, mb, lb = batched_capture(prompts_b)
print(f"Captured 12 prompts in {time.perf_counter() - t1:.1f}s")

def pad_off(m):
    return len(m) - int(m.sum())

N = len(chosen)
pa_pad = [pad_off(ma[i]) + pos_a[i] for i in range(N)]
pb_pad = [pad_off(mb[i]) + pos_b[i] for i in range(N)]

ha = torch.stack([va[:, i, pa_pad[i], :] for i in range(N)], dim=1)
hb = torch.stack([vb[:, i, pb_pad[i], :] for i in range(N)], dim=1)
h_all = torch.cat([ha, hb], dim=1)  # [29, 2N, d]
h_last = torch.cat([va[:, :, -1, :], vb[:, :, -1, :]], dim=1)

fa = [first_tokens(lm, na.facts) for _, _, na, _ in chosen]
fb = [first_tokens(lm, nb.facts) for _, _, _, nb in chosen]
aa = [first_tokens(lm, na.answers) for _, _, na, _ in chosen]
ab = [first_tokens(lm, nb.answers) for _, _, _, nb in chosen]
f_all = fa + fb
a_all = aa + ab

norm_fn = _final_norm(model)
lm_head = model.lm_head

t2 = time.perf_counter()
print("\n=== RAW OUTPUT-STEP FOUND ACROSS ALL 29 LAYERS (12 dev survivors, 6 categories) ===")
print("Layer | Found_raw3 | Found_raw1 | AnsAtPhrase3 | AnsAtLast3 | MedFactRank | MeanFactProb | MeanRandMax32 | Unrel_hit3")
gen = torch.Generator().manual_seed(0)
with torch.no_grad():
    for l in range(29):
        probs = torch.softmax(lm_head(norm_fn(h_all[l])), dim=-1)  # [12, V]
        top3 = torch.topk(probs, 3, dim=-1).indices.tolist()
        # 32 random-direction vectors scaled to mean norm of h_all[l]
        r = torch.randn(32, h_all.shape[2], generator=gen)
        r = r / r.norm(dim=-1, keepdim=True) * h_all[l].norm(dim=-1).mean()
        r_probs = torch.softmax(lm_head(norm_fn(r)), dim=-1)  # [32, V]
        r_max = r_probs.max(dim=0).values  # 32-sample max (~97th pct), fast!

        f3 = sum(1 for i in range(2*N) if any(t in f_all[i] and probs[i, t] > r_max[t] for t in top3[i]))
        f3_noctrl = sum(1 for i in range(2*N) if any(t in f_all[i] for t in top3[i]))
        f1 = sum(1 for i in range(2*N) if top3[i][0] in f_all[i] and probs[i, top3[i][0]] > r_max[top3[i][0]])
        ap3 = sum(1 for i in range(2*N) if any(t in a_all[i] and probs[i, t] > r_max[t] for t in top3[i]))
        last_top3 = torch.topk(torch.softmax(lm_head(norm_fn(h_last[l])), dim=-1), 3, dim=-1).indices.tolist()
        al3 = sum(1 for i in range(2*N) if any(t in a_all[i] for t in last_top3[i]))
        unrel_hit = sum(1 for i in range(2*N) if any(t in f_all[i] for t in top3[(i + 1) % (2*N)]))

        # Fast rank without full argsort: count how many tokens exceed best fact prob
        ranks = []
        fprobs = []
        rmaxs = []
        for i in range(2*N):
            best_ft = max(f_all[i], key=lambda t: float(probs[i, t]))
            bp = float(probs[i, best_ft])
            ranks.append(int((probs[i] > bp).sum()))
            fprobs.append(bp)
            rmaxs.append(float(r_max[best_ft]))
        med_rank = sorted(ranks)[N]
        print(f"L{l:02d}   | {f3:2d}/12({f3_noctrl:2d}) | {f1:2d}/12      | {ap3:2d}/12        | {al3:2d}/12      | {med_rank:6d}      | {sum(fprobs)/(2*N):.4f}       | {sum(rmaxs)/(2*N):.5f}       | {unrel_hit}/12")
print(f"Found table took {time.perf_counter() - t2:.1f}s")

# Print what L28 predicts at phrase_end for each of the 6 A prompts (what Tuned Lens is trained to match!)
print("\n=== WHAT L28 (FINAL PREDICTION) AT phrase_end ACTUALLY PREDICTS ===")
with torch.no_grad():
    p28 = torch.softmax(lm_head(norm_fn(ha[28])), dim=-1)
    for i, (qa, _, na, _) in enumerate(chosen):
        t3 = torch.topk(p28[i], 3)
        s = ", ".join(f"{tok.decode([int(idx)])!r}({float(v):.2f})" for v, idx in zip(t3.values, t3.indices))
        print(f"  [{qa.category}] phrase_end={tok.decode([int(va[0, i, pa_pad[i]] if False else enc_tok) ]) if False else qa.phrase.split()[-1]!r} -> L28 top3: {s} | true_fact={qa.fact!r}")

# Check ALL tokens inside phrase for prompt A (which token inside phrase has best fact prob at layers 14,18,22,26?)
print("\n=== BEST LAYER & POSITION INSIDE PHRASE FOR RAW FACT PROB (A prompts) ===")
with torch.no_grad():
    for i, (qa, _, na, _) in enumerate(chosen):
        oa = pad_off(ma[i])
        s_idx, e_idx = span_a[i]
        best_p, best_l, best_pos_off, best_tok = 0.0, -1, -1, ""
        # Check layers 10..28 across phrase tokens
        for l in range(10, 29):
            vecs = va[l, i, oa + s_idx : oa + e_idx + 1, :]  # [P, d]
            pr = torch.softmax(lm_head(norm_fn(vecs)), dim=-1)
            for p_off in range(vecs.shape[0]):
                fp = max(float(pr[p_off, t]) for t in fa[i])
                if fp > best_p:
                    best_p, best_l, best_pos_off = fp, l, p_off
        phrase_ids = tok(prompts_a[i], add_special_tokens=False).input_ids[s_idx : e_idx + 1]
        best_tok = tok.decode([phrase_ids[best_pos_off]])
        last_tok = tok.decode([phrase_ids[-1]])
        end_best_p = max(max(float(torch.softmax(lm_head(norm_fn(va[l, i, oa + e_idx])), dim=-1)[t]) for t in fa[i]) for l in range(10, 29))
        print(f"  [{qa.category}] fact={qa.fact!r}: best inside phrase at L{best_l:02d} pos={best_pos_off}/{len(phrase_ids)-1} ({best_tok!r}) p={best_p:.4f} vs phrase_end ({last_tok!r}) max_p={end_best_p:.4f}")

# Now Swapped at 4 layers [0, 14, 18, 22] on first 4 pairs (person-birthcity, univ-hqcity, novel-author, capital-cntry)
def batched_replace_spans(prompts, layer, spans_a_pad, vecs_b_list):
    enc = tok(prompts, padding=True, padding_side="left", return_tensors="pt")
    ids, mask = enc["input_ids"], enc["attention_mask"]
    pos_ids = (mask.cumsum(-1) - 1).clamp(min=0)
    blocks = _blocks(model)
    def rep(h):
        ch = h.clone()
        for bi, (pos_list, v_list) in enumerate(zip(spans_a_pad, vecs_b_list)):
            for p, v in zip(pos_list, v_list):
                ch[bi, p] = v.to(device=h.device, dtype=h.dtype)
        return ch
    hs = []
    if layer == 0:
        hs.append(blocks[0].register_forward_pre_hook(lambda m, a, kw: ((rep(a[0]), *a[1:]), kw) if a else (a, {**kw, "hidden_states": rep(kw["hidden_states"])}), with_kwargs=True))
    else:
        hs.append(blocks[layer - 1].register_forward_hook(lambda m, a, o: rep(o)))
    try:
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask, position_ids=pos_ids, use_cache=False).logits
    finally:
        for h in hs:
            h.remove()
    return logits[:, -1]

print("\n=== SWAPPED ON 4 PAIRS (single phrase_end vs phrase-tail alignment) ===")
t3 = time.perf_counter()
for l in [0, 14, 18, 22]:
    sw = batched_replace_spans(prompts_a[:4], l, [[p] for p in pa_pad[:4]], [[hb[l, i]] for i in range(4)])
    tops = sw.argmax(-1).tolist()
    mb = sum(1 for i in range(4) if tops[i] in ab[i])
    ka = sum(1 for i in range(4) if tops[i] in aa[i])
    det = [f"P{i}({chosen[i][0].category[:6]}):{tok.decode([tops[i]])!r}({'B' if tops[i] in ab[i] else ('A' if tops[i] in aa[i] else 'X')})" for i in range(4)]
    print(f"L{l:02d} single-pos: movedB={mb}/4 keptA={ka}/4 | {' '.join(det)}")
    if l > 0:
        spans_a_list, vecs_b_list = [], []
        for i in range(4):
            k = min(span_a[i][1] - span_a[i][0] + 1, span_b[i][1] - span_b[i][0] + 1)
            oa, ob = pad_off(ma[i]), pad_off(mb[i])
            pa_s = [oa + span_a[i][1] - k + 1 + j for j in range(k)]
            pb_s = [ob + span_b[i][1] - k + 1 + j for j in range(k)]
            spans_a_list.append(pa_s)
            vecs_b_list.append([vb[l, i, p] for p in pb_s])
        sw2 = batched_replace_spans(prompts_a[:4], l, spans_a_list, vecs_b_list)
        tops2 = sw2.argmax(-1).tolist()
        mb2 = sum(1 for i in range(4) if tops2[i] in ab[i])
        ka2 = sum(1 for i in range(4) if tops2[i] in aa[i])
        det2 = [f"P{i}:{tok.decode([tops2[i]])!r}({'B' if tops2[i] in ab[i] else ('A' if tops2[i] in aa[i] else 'X')})" for i in range(4)]
        print(f"L{l:02d} phrase-all: movedB={mb2}/4 keptA={ka2}/4 | {' '.join(det2)}")
print(f"Swapped done in {time.perf_counter() - t3:.1f}s")
