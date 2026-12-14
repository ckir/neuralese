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

# Pick 6 dev pairs: 2 person-birthcity-cntry, 2 univ-hqcity-cntry, 2 non-conc (one with entity at phrase_end, one without)
chosen = []
for cat, cnt in (("person-birthcity-cntry", 2), ("univ-hqcity-cntry", 2), ("novel-author-birthcity", 1), ("capital-cntry-president", 1)):
    matches = [p for p in dev_pairs if p[0].category == cat]
    chosen.extend(matches[:cnt])

t0 = time.perf_counter()
model_id, rev = pins.MODELS["qwen"]
mdir = fetch.cache_dir() / "models"
model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=torch.float32, cache_dir=mdir, local_files_only=True).eval()
tok = AutoTokenizer.from_pretrained(model_id, revision=rev, cache_dir=mdir, local_files_only=True)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
lm = LoadedModel(model, tok, model_id, rev, "float32", "cpu")
print(f"Loaded locally in {time.perf_counter() - t0:.1f}s")

prompts_a = [prefixes[qa.category] + qa.prompt for qa, _, _, _ in chosen]
prompts_b = [prefixes[qb.category] + qb.prompt for _, qb, _, _ in chosen]
pos_a = [phrase_end(lm, p, qa.phrase) for (qa, _, _, _), p in zip(chosen, prompts_a)]
pos_b = [phrase_end(lm, p, qb.phrase) for (_, qb, _, _), p in zip(chosen, prompts_b)]

# Also get phrase start token positions for all-phrase-positions swap check
def phrase_span(p_txt, phrase):
    idx = p_txt.lower().find(phrase.lower())
    enc = tok(p_txt, return_offsets_mapping=True, add_special_tokens=False)
    idxs = [k for k, (s, e) in enumerate(enc["offset_mapping"]) if e > idx and s < idx + len(phrase)]
    return idxs[0], idxs[-1]

span_a = [phrase_span(p, qa.phrase) for (qa, _, _, _), p in zip(chosen, prompts_a)]
span_b = [phrase_span(p, qb.phrase) for (_, qb, _, _), p in zip(chosen, prompts_b)]
for i, (qa, qb, _, _) in enumerate(chosen):
    print(f"Pair {i} [{qa.category}]: spanA={span_a[i]} (len={span_a[i][1]-span_a[i][0]+1}), spanB={span_b[i]} (len={span_b[i][1]-span_b[i][0]+1})")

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
va, ma, la = batched_capture(prompts_a)
vb, mb, lb = batched_capture(prompts_b)
print(f"Captured 12 prompts (all 29 layers) in {time.perf_counter() - t1:.1f}s")

def pad_off(m):
    return len(m) - int(m.sum())

pa_pad = [pad_off(ma[i]) + pos_a[i] for i in range(6)]
pb_pad = [pad_off(mb[i]) + pos_b[i] for i in range(6)]

ha = torch.stack([va[:, i, pa_pad[i], :] for i in range(6)], dim=1)
hb = torch.stack([vb[:, i, pb_pad[i], :] for i in range(6)], dim=1)
h_all = torch.cat([ha, hb], dim=1)  # [29, 12, d]
h_last = torch.cat([va[:, :, -1, :], vb[:, :, -1, :]], dim=1)

fa = [first_tokens(lm, na.facts) for _, _, na, _ in chosen]
fb = [first_tokens(lm, nb.facts) for _, _, _, nb in chosen]
aa = [first_tokens(lm, na.answers) for _, _, na, _ in chosen]
ab = [first_tokens(lm, nb.answers) for _, _, _, nb in chosen]
f_all = fa + fb
a_all = aa + ab
pf_all = fb + fa

norm_fn = _final_norm(model)
lm_head = model.lm_head

print("\n=== RAW OUTPUT-STEP FOUND ACROSS 29 LAYERS (12 dev survivors) ===")
print("Layer | Found_raw3 | Found_raw1 | AnsAtPhrase3 | AnsAtLast3 | BestFactRank_median | MeanFactProb | MeanRandP99")
gen = torch.Generator().manual_seed(0)
with torch.no_grad():
    for l in range(29):
        probs = torch.softmax(lm_head(norm_fn(h_all[l])), dim=-1)  # [12, V]
        top3 = torch.topk(probs, 3, dim=-1).indices.tolist()
        # 16 random direction vectors matched to mean norm? No, match each row norm (8 draws x 12 = 96 vectors)
        r = torch.randn(8, 12, h_all.shape[2], generator=gen)
        r = r / r.norm(dim=-1, keepdim=True) * h_all[l].norm(dim=-1, keepdim=True)[None]
        r_probs = torch.softmax(lm_head(norm_fn(r.reshape(-1, h_all.shape[2]))), dim=-1)
        p99 = torch.quantile(r_probs, 0.99, dim=0)

        f3 = sum(1 for i in range(12) if any(t in f_all[i] and probs[i, t] > p99[t] for t in top3[i]))
        f1 = sum(1 for i in range(12) if top3[i][0] in f_all[i] and probs[i, top3[i][0]] > p99[top3[i][0]])
        ap3 = sum(1 for i in range(12) if any(t in a_all[i] and probs[i, t] > p99[t] for t in top3[i]))
        last_top3 = torch.topk(torch.softmax(lm_head(norm_fn(h_last[l])), dim=-1), 3, dim=-1).indices.tolist()
        al3 = sum(1 for i in range(12) if any(t in a_all[i] for t in last_top3[i]))

        # Best fact rank
        ranks = []
        fprobs = []
        cp99s = []
        order = torch.argsort(probs, dim=-1, descending=True)
        for i in range(12):
            pos_map = {int(tid): idx for idx, tid in enumerate(order[i, :5000].tolist())}
            ranks.append(min((pos_map.get(t, 5000) for t in f_all[i]), default=5000))
            fprobs.append(max(float(probs[i, t]) for t in f_all[i]))
            cp99s.append(max(float(p99[t]) for t in f_all[i]))
        med_rank = sorted(ranks)[6]
        print(f"L{l:02d}   | {f3:2d}/12      | {f1:2d}/12      | {ap3:2d}/12        | {al3:2d}/12      | {med_rank:5d}               | {sum(fprobs)/12:.4f}       | {sum(cp99s)/12:.5f}")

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

print("\n=== SWAPPED SINGLE-POS (phrase_end) ON 6 PAIRS ===")
t2 = time.perf_counter()
for l in [0, 10, 14, 18, 22, 26, 27]:
    sw = batched_replace_spans(prompts_a, l, [[p] for p in pa_pad], [[hb[l, i]] for i in range(6)])
    tops = sw.argmax(-1).tolist()
    mb = sum(1 for i in range(6) if tops[i] in ab[i])
    ka = sum(1 for i in range(6) if tops[i] in aa[i])
    details = [f"P{i}:{tok.decode([tops[i]])!r}({'B' if tops[i] in ab[i] else ('A' if tops[i] in aa[i] else 'X')})" for i in range(6)]
    print(f"L{l:02d} single-pos: movedB={mb}/6 keptA={ka}/6 | {' '.join(details)}")

# Also test swapping ALL phrase tokens (on same-len pairs or last K tokens of phrase!) AND swapping ALL tokens from phrase_start..phrase_end?
# Check pairs with same phrase length (if any) or truncate/align last min_len tokens of phrase!
print("\n=== SWAPPED ALL-PHRASE (aligned from phrase_end backwards, or exact when len matches) ===")
for l in [14, 18, 22]:
    spans_a_list, vecs_b_list = [], []
    for i in range(6):
        la = span_a[i][1] - span_a[i][0] + 1
        lb_len = span_b[i][1] - span_b[i][0] + 1
        k = min(la, lb_len)
        # align last k tokens of phrase (which includes entity + trailing words!)
        oa, ob = pad_off(ma[i]), pad_off(mb[i])
        pa_s = [oa + span_a[i][1] - k + 1 + j for j in range(k)]
        pb_s = [ob + span_b[i][1] - k + 1 + j for j in range(k)]
        spans_a_list.append(pa_s)
        vecs_b_list.append([vb[l, i, p] for p in pb_s])
    sw = batched_replace_spans(prompts_a, l, spans_a_list, vecs_b_list)
    tops = sw.argmax(-1).tolist()
    mb_cnt = sum(1 for i in range(6) if tops[i] in ab[i])
    ka_cnt = sum(1 for i in range(6) if tops[i] in aa[i])
    details = [f"P{i}:{tok.decode([tops[i]])!r}({'B' if tops[i] in ab[i] else ('A' if tops[i] in aa[i] else 'X')})" for i in range(6)]
    print(f"L{l:02d} phrase-tail: movedB={mb_cnt}/6 keptA={ka_cnt}/6 | {' '.join(details)}")
print(f"Done in {time.perf_counter() - t2:.1f}s")
