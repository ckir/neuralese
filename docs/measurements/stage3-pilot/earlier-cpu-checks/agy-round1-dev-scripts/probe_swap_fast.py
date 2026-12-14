import pickle
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from neuralese import pins, fetch
from neuralese.thoughts.model import LoadedModel, _blocks
from neuralese.thoughts.positions import phrase_end
from neuralese.thoughts.filters import first_tokens

torch.set_num_threads(4)

with open("/tmp/agy-neuralese-stage3/cache.pkl", "rb") as f:
    cache = pickle.load(f)

kept_pairs = cache["kept_pairs"]
prefixes = cache["prefixes"]
dev_pairs = [(qa, qb, na, nb) for qa, qb, na, nb in kept_pairs if qa.split == "development"]

chosen = [
    next(p for p in dev_pairs if p[0].category == cat)
    for cat in ("person-birthcity-cntry", "univ-hqcity-cntry", "novel-author-birthcity", "capital-cntry-president")
]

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
va, ma, la = batched_capture(prompts_a)
vb, mb_mask, lb = batched_capture(prompts_b)
print(f"Captured 8 prompts in {time.perf_counter() - t1:.1f}s")

def pad_off(m):
    return len(m) - int(m.sum())

pa_pad = [pad_off(ma[i]) + pos_a[i] for i in range(4)]
pb_pad = [pad_off(mb_mask[i]) + pos_b[i] for i in range(4)]
aa = [first_tokens(lm, na.answers) for _, _, na, _ in chosen]
ab = [first_tokens(lm, nb.answers) for _, _, _, nb in chosen]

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

for l in [10, 14, 18, 22, 26]:
    if l != 14:  # already have L14 single-pos
        sw = batched_replace_spans(prompts_a, l, [[p] for p in pa_pad], [[vb[l, i, pb_pad[i]]] for i in range(4)])
        tops = sw.argmax(-1).tolist()
        moved_b = sum(1 for i in range(4) if tops[i] in ab[i])
        kept_a = sum(1 for i in range(4) if tops[i] in aa[i])
        det = [f"P{i}({chosen[i][0].category[:6]}):{tok.decode([tops[i]])!r}({'B' if tops[i] in ab[i] else ('A' if tops[i] in aa[i] else 'X')})" for i in range(4)]
        print(f"L{l:02d} single-pos: movedB={moved_b}/4 keptA={kept_a}/4 | {' '.join(det)}")
    if l in (14, 18, 22):
        spans_a_list, vecs_b_list = [], []
        for i in range(4):
            k = min(span_a[i][1] - span_a[i][0] + 1, span_b[i][1] - span_b[i][0] + 1)
            oa, ob = pad_off(ma[i]), pad_off(mb_mask[i])
            pa_s = [oa + span_a[i][1] - k + 1 + j for j in range(k)]
            pb_s = [ob + span_b[i][1] - k + 1 + j for j in range(k)]
            spans_a_list.append(pa_s)
            vecs_b_list.append([vb[l, i, p] for p in pb_s])
        sw2 = batched_replace_spans(prompts_a, l, spans_a_list, vecs_b_list)
        tops2 = sw2.argmax(-1).tolist()
        moved_b2 = sum(1 for i in range(4) if tops2[i] in ab[i])
        kept_a2 = sum(1 for i in range(4) if tops2[i] in aa[i])
        det2 = [f"P{i}({chosen[i][0].category[:6]}):{tok.decode([tops2[i]])!r}({'B' if tops2[i] in ab[i] else ('A' if tops2[i] in aa[i] else 'X')})" for i in range(4)]
        print(f"L{l:02d} phrase-all: movedB={moved_b2}/4 keptA={kept_a2}/4 | {' '.join(det2)}")
print("ALL DONE")
