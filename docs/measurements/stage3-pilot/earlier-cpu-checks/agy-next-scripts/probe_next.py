import csv, json, os, pickle, time
os.environ["OMP_NUM_THREADS"] = "4"
import torch
torch.set_num_threads(4)

from collections import defaultdict
from neuralese import fetch, pins
from neuralese.thoughts import model as M
from neuralese.thoughts.filters import accepted_names, first_tokens
from neuralese.thoughts.positions import _occurrences, phrase_end
from neuralese.thoughts.questions import load_questions

t0 = time.time()
rec_path = "docs/measurements/stage0-gpu/leaks-fixed/count-qwen-36302.json"
rec = json.load(open(rec_path))
csv_path = fetch.fetch_pinned(pins.TWOHOP_URL, pins.TWOHOP_SHA256, "TwoHopFact.csv")
qs = {q.uid: q for q in load_questions(csv_path) if q.split == "train"}

e1_by_uid = {}
with open(csv_path, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        u = int(row["uid"])
        if u in qs:
            e1_by_uid[u] = row.get("e1.value", "")

line = lambda p, v: f"{p} {v.rstrip('.')}.\n"
prefix = {c: "".join(line(qs[u].prompt, qs[u].answer) for u in us) for c, us in rec["example_uids"].items()}

pairs = []
for a, b in rec["pair_uids"]:
    if a not in qs or b not in qs:
        continue
    qa, qb = qs[a], qs[b]
    na, nb = accepted_names(qa, prefix[qa.category]), accepted_names(qb, prefix[qb.category])
    if na.facts and na.answers and nb.facts and nb.answers:
        pairs.append((qa, qb, na, nb))

# Reproduce deterministic sample40 + swap20 from train ONLY
import random
rng = random.Random(0)
idx_s = list(range(len(pairs)))
rng.shuffle(idx_s)
sample40 = [pairs[i] for i in idx_s[:40]]
rng2 = random.Random(1)
idx_sw = list(range(len(sample40)))
rng2.shuffle(idx_sw)
swap20 = [sample40[i] for i in idx_sw[:20]]

# Load local qwen model
from transformers import AutoModelForCausalLM, AutoTokenizer
mid, rev = pins.MODELS["qwen"]
cache = fetch.cache_dir() / "models"
model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.float32, cache_dir=cache, local_files_only=True)
tok = AutoTokenizer.from_pretrained(mid, revision=rev, cache_dir=cache, local_files_only=True)
model.eval()
lm = M.LoadedModel(model, tok, mid, rev, "float32", "cpu")

TEMPL = {"born", "located", "capital", "character", "university", "'", "!'"}

items = []
partner = []
for k, (qa, qb, na, nb) in enumerate(swap20):
    items += [(qa, na, k), (qb, nb, k)]
    partner += [2 * k + 1, 2 * k]

N = len(items)
L = M.n_layers(lm)
caps = []
for i, (q, n, k) in enumerate(items):
    p = prefix[q.category] + q.prompt
    ids, offsets = M._encode(lm, p)
    pe = phrase_end(lm, p, q.phrase)
    start = _occurrences(p, q.phrase)[0]
    ps = min(j for j, (s, e) in enumerate(offsets) if e > start and s < e)
    qstart = min(j for j, (s, e) in enumerate(offsets) if s >= len(prefix[q.category]) and s < e)
    last = ids.shape[1] - 1
    w = tok.decode([int(ids[0, pe])]).strip()
    kind = "template" if w in TEMPL else "e1"
    e1 = e1_by_uid[q.uid]
    idx_e1 = p.lower().find(e1.lower(), start)
    assert idx_e1 >= 0, (q.uid, e1, q.phrase)
    e1_end_char = idx_e1 + len(e1)
    e1_toks = [j for j, (s, e) in enumerate(offsets) if e == e1_end_char and s < e]
    if not e1_toks:
        e1_toks = [j for j, (s, e) in enumerate(offsets) if s < e1_end_char <= e]
    e1_end = e1_toks[-1]
    c = M.capture(lm, p)
    caps.append(dict(
        q=q, n=n, k=k, ids=c.input_ids, offsets=offsets, ps=ps, pe=pe, e1_end=e1_end,
        qstart=qstart, last=last, kind=kind, vectors=c.vectors, top_last=int(c.logits_last.argmax())
    ))

print(f"Captured {N} items in {time.time()-t0:.1f}s; template={sum(c['kind']=='template' for c in caps)}, e1={sum(c['kind']=='e1' for c in caps)}", flush=True)

# 1. Check iso-self (pa: vs pa+1:) at L00, L10, L16, L22, L23 AND site swaps at e1_end and pe+1
blocks = M._blocks(lm.model)
base = lm.model.model
ans = [sorted(first_tokens(lm, c["n"].answers)) for c in caps]
fact = [sorted(first_tokens(lm, c["n"].facts)) for c in caps]

def run_batched_interventions(i_a, rows):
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
    seen_kw_mask = [False]
    handles = []
    handles.append(blocks[0].register_forward_pre_hook(
        lambda mod, a, kw: (None if (h := replace(a[0] if a else kw["hidden_states"], 0)) is None
                            else ((h, *a[1:]), kw) if a else (a, {**kw, "hidden_states": h})), with_kwargs=True))
    for j, blk in enumerate(blocks):
        handles.append(blk.register_forward_hook(lambda mod, a, o, j=j: replace(o, j + 1)))
        if use_mask:
            def pre(mod, a, kw, j=j):
                if "attention_mask" in kw:
                    seen_kw_mask[0] = True
                return (a, {**kw, "attention_mask": masks_for(j)})
            handles.append(blk.self_attn.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        with torch.no_grad():
            h = base(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
            logits = lm.model.lm_head(h).float()
    finally:
        for hd in handles:
            hd.remove()
    return logits.argmax(-1).tolist(), seen_kw_mask[0]

# Test iso-self variants and site swaps on all 40 swap20 items
layers_test = [0, 10, 16, 22, 23]
stats = defaultdict(lambda: [0, 0])  # [hits, total]
kw_ok = True
t1 = time.time()
for i_a in range(N):
    i_b = partner[i_a]
    A, B = caps[i_a], caps[i_b]
    pa, pb = A["pe"], B["pe"]
    qs_a = A["qstart"]
    rows = []
    for l in layers_test:
        va, vb = A["vectors"][l, pa], B["vectors"][l, pb]
        # pilot.py exact iso-self: pa: blocked from qs_a:pa
        rows.append((f"iso_self_pa_{A['kind']}", l, {pa: va}, pa, qs_a, pa))
        # tail-only iso-self: pa+1: blocked from qs_a:pa (pa itself CAN read qs_a:pa)
        rows.append((f"iso_self_tail_{A['kind']}", l, {pa: va}, pa + 1, qs_a, pa))
        # also check pe+1 (first tail token) single-B and tail-iso-B (pe+1: blocked from qs_a:pe+1)
        rows.append((f"single_pe1_{A['kind']}", l, {pa + 1: B["vectors"][l, pb + 1]}, None, 0, 0))
        rows.append((f"iso_pe1_{A['kind']}", l, {pa + 1: B["vectors"][l, pb + 1]}, pa + 1, qs_a, pa + 1))
        rows.append((f"iso_self_pe1_{A['kind']}", l, {pa + 1: A["vectors"][l, pa + 1]}, pa + 1, qs_a, pa + 1))
        # check e1_end single-B (note: on e1-end items this equals single-B at pe)
        rows.append((f"single_e1_{A['kind']}", l, {A["e1_end"]: B["vectors"][l, B["e1_end"]]}, None, 0, 0))
        rows.append((f"iso_e1_{A['kind']}", l, {A["e1_end"]: B["vectors"][l, B["e1_end"]]}, pa + 1, qs_a, pa + 1))
    tops, seen_kw = run_batched_interventions(i_a, rows)
    kw_ok = kw_ok and seen_kw
    for r, row in enumerate(rows):
        name, l = row[0], row[1]
        top = tops[r]
        if "self" in name:
            hit = top in ans[i_a]
        else:
            hit = top in ans[i_b]
        stats[(name, l)][0] += int(hit)
        stats[(name, l)][1] += 1

print(f"Swaps done in {time.time()-t1:.1f}s (attention_mask kwarg seen={kw_ok})", flush=True)
for l in layers_test:
    print(f"L{l:02d}: " + " | ".join(f"{k}={v[0]}/{v[1]}({v[0]/v[1]:.2f})" for (k, ll), v in sorted(stats.items()) if ll == l))

# 2. Check Found & median fact_rank at e1_end, pe, pe+1, last-1, last for all 29 layers on swap20
print("\n== FOUND / MED FACT RANK / ANSWER LEAK BY SITE (raw & catcen across swap20, n=40) ==", flush=True)
bycat = defaultdict(list)
for i, c in enumerate(caps):
    bycat[c["q"].category].append(i)

for pk in ("e1_end", "pe", "pe+1", "last-1", "last"):
    print(f"\n--- site {pk} ---")
    for l in [0, 4, 8, 12, 16, 20, 21, 22, 23, 24, 26, 28]:
        vecs = []
        for c in caps:
            pos = {"e1_end": c["e1_end"], "pe": c["pe"], "pe+1": min(c["pe"]+1, c["last"]),
                   "last-1": max(c["pe"], c["last"]-1), "last": c["last"]}[pk]
            vecs.append(c["vectors"][l, pos])
        X = torch.stack(vecs)
        Mi = torch.empty_like(X)
        for i in range(N):
            same = [j for j in bycat[caps[i]["q"].category] if caps[j]["k"] != caps[i]["k"]]
            if len(same) >= 4:
                Mi[i] = X[same].mean(0)
            else:
                others = [j for j in range(N) if caps[j]["k"] != caps[i]["k"]]
                Mi[i] = X[others].mean(0)
        outs = []
        for ro in ("raw", "catcen"):
            V = X if ro == "raw" else X - Mi
            logits = M.read_out(lm, V).float()
            franks, top3_fact, top3_ans = [], 0, 0
            t_franks = []
            for i in range(N):
                lo_i = logits[i]
                rk = min(int((lo_i >= lo_i[t]).sum()) - 1 for t in fact[i])
                franks.append(rk)
                if caps[i]["kind"] == "template":
                    t_franks.append(rk)
                top3 = lo_i.topk(3).indices.tolist()
                if any(t in fact[i] for t in top3):
                    top3_fact += 1
                if any(t in ans[i] for t in top3):
                    top3_ans += 1
            franks.sort(); t_franks.sort()
            outs.append(f"{ro}: top3_f={top3_fact}/{N} top3_a={top3_ans}/{N} med_rk={franks[N//2]} templ_med={t_franks[len(t_franks)//2]}")
        print(f"L{l:02d} " + " || ".join(outs), flush=True)
