import csv, json, os, random, time
os.environ["OMP_NUM_THREADS"] = "4"
import torch
torch.set_num_threads(4)

from collections import defaultdict
from transformers import AutoModelForCausalLM, AutoTokenizer
from neuralese import fetch, pins
from neuralese.thoughts import model as M
from neuralese.thoughts.filters import accepted_names, first_tokens
from neuralese.thoughts.positions import _occurrences, phrase_end
from neuralese.thoughts.questions import load_questions

t0 = time.time()
rec = json.load(open("docs/measurements/stage0-gpu/leaks-fixed/count-qwen-36302.json"))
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

rng = random.Random(0)
idx_s = list(range(len(pairs))); rng.shuffle(idx_s)
sample40 = [pairs[i] for i in idx_s[:40]]
rng2 = random.Random(1)
idx_sw = list(range(len(sample40))); rng2.shuffle(idx_sw)
swap20 = [sample40[i] for i in idx_sw[:20]]

mid, rev = pins.MODELS["qwen"]
cache = fetch.cache_dir() / "models"
model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.float32, cache_dir=cache, local_files_only=True)
tok = AutoTokenizer.from_pretrained(mid, revision=rev, cache_dir=cache, local_files_only=True)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model.eval()
lm = M.LoadedModel(model, tok, mid, rev, "float32", "cpu")
print(f"Loaded in {time.time()-t0:.1f}s", flush=True)

TEMPL = {"born", "located", "capital", "character", "university", "'", "!'"}
items, partner, prompts = [], [], []
for k, (qa, qb, na, nb) in enumerate(swap20):
    items += [(qa, na, k), (qb, nb, k)]
    partner += [2 * k + 1, 2 * k]
    prompts += [prefix[qa.category] + qa.prompt, prefix[qb.category] + qb.prompt]

N = len(items)
L = M.n_layers(lm)
blocks = M._blocks(lm.model)

# Batched capture of all 40 prompts in 2 batches of 20
enc = tok(prompts, padding=True, padding_side="left", return_tensors="pt")
input_ids_all = enc["input_ids"]
mask_all = enc["attention_mask"]
S_max = input_ids_all.shape[1]

all_vecs = [None] * L  # will hold [N, S_max, D] per layer? No, store only needed sites to keep RAM small
caps = []
for i, (q, n, k) in enumerate(items):
    p = prompts[i]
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
    e1_end_char = idx_e1 + len(e1)
    e1_toks = [j for j, (s, e) in enumerate(offsets) if e == e1_end_char and s < e]
    if not e1_toks:
        e1_toks = [j for j, (s, e) in enumerate(offsets) if s < e1_end_char <= e]
    e1_end = e1_toks[-1]
    pad_len = int((mask_all[i] == 0).sum())
    assert pad_len + ids.shape[1] == S_max
    caps.append(dict(
        uid=q.uid, cat=q.category, fact_str=q.fact, ans_str=q.answer, e1_str=e1, k=k,
        ids=ids[0], ps=ps, pe=pe, e1_end=e1_end, qstart=qstart, last=last, pad_len=pad_len,
        kind=kind, site_vecs={pk: torch.empty(L, model.config.hidden_size) for pk in ("e1_end", "pe", "pe+1", "last-1", "last")},
        fact_toks=sorted(first_tokens(lm, n.facts)),
        ans_toks=sorted(first_tokens(lm, n.answers)),
    ))

t_cap = time.time()
for b0 in range(0, N, 20):
    b1 = min(N, b0 + 20)
    b_ids = input_ids_all[b0:b1]
    b_mask = mask_all[b0:b1]
    b_pos = (b_mask.cumsum(-1) - 1).clamp(min=0)
    seen = [None] * L
    def on_in(mod, a, kw):
        h = a[0] if a else kw["hidden_states"]
        seen[0] = h.detach().cpu()
    handles = [blocks[0].register_forward_pre_hook(on_in, with_kwargs=True)]
    for j, blk in enumerate(blocks):
        def on_out(mod, a, o, j=j):
            seen[j + 1] = o.detach().cpu()
        handles.append(blk.register_forward_hook(on_out))
    try:
        with torch.no_grad():
            logits = lm.model(input_ids=b_ids, attention_mask=b_mask, position_ids=b_pos, use_cache=False).logits
    finally:
        for hd in handles:
            hd.remove()
    for bi in range(b1 - b0):
        c = caps[b0 + bi]
        pad = c["pad_len"]
        pos_map = {
            "e1_end": pad + c["e1_end"],
            "pe": pad + c["pe"],
            "pe+1": pad + min(c["pe"] + 1, c["last"]),
            "last-1": pad + max(c["pe"], c["last"] - 1),
            "last": S_max - 1,
        }
        for l in range(L):
            for pk, p_idx in pos_map.items():
                c["site_vecs"][pk][l] = seen[l][bi, p_idx]
        c["top_last"] = int(logits[bi, -1].argmax())
    print(f"Batch {b0}:{b1} captured in {time.time()-t_cap:.1f}s", flush=True)

# Sanity check batch capture vs single capture on item 0
c0_single = M.capture(lm, prompts[0])
diff0 = (c0_single.vectors[:, caps[0]["pe"]] - caps[0]["site_vecs"]["pe"]).abs().max().item()
print(f"Capture sanity item 0 pe max abs diff: {diff0:.2e}", flush=True)

bycat = defaultdict(list)
for i, c in enumerate(caps):
    bycat[c["cat"]].append(i)

print("\n== READOUT BY SITE ON SWAP20 (N=40; template=32, e1=8) ==", flush=True)
for pk in ("e1_end", "pe", "pe+1", "last-1", "last"):
    print(f"\n--- site {pk} ---")
    for l in [0, 8, 12, 16, 20, 22, 23, 24, 26, 28]:
        X = torch.stack([c["site_vecs"][pk][l] for c in caps])
        Mi = torch.empty_like(X)
        for i in range(N):
            same = [j for j in bycat[caps[i]["cat"]] if caps[j]["k"] != caps[i]["k"]]
            if len(same) >= 4:
                Mi[i] = X[same].mean(0)
            else:
                others = [j for j in range(N) if caps[j]["k"] != caps[i]["k"]]
                Mi[i] = X[others].mean(0)
        parts = []
        for ro in ("raw", "catcen"):
            V = X if ro == "raw" else X - Mi
            logits = M.read_out(lm, V).float()
            franks, top3_f, top3_a, t_franks = [], 0, 0, []
            for i in range(N):
                lo_i = logits[i]
                rk = min(int((lo_i >= lo_i[t]).sum()) - 1 for t in caps[i]["fact_toks"])
                franks.append(rk)
                if caps[i]["kind"] == "template":
                    t_franks.append(rk)
                top3 = lo_i.topk(3).indices.tolist()
                if any(t in caps[i]["fact_toks"] for t in top3):
                    top3_f += 1
                if any(t in caps[i]["ans_toks"] for t in top3):
                    top3_a += 1
            franks.sort(); t_franks.sort()
            parts.append(f"{ro}: f3={top3_f}/{N} a3={top3_a}/{N} med={franks[N//2]} tmed={t_franks[len(t_franks)//2]}")
        print(f"L{l:02d} " + " || ".join(parts), flush=True)

# Part 2: iso-self (pa: vs pa+1:) & site swaps at e1_end / pe+1 on 8 items (4 template, 4 e1)
templ_idx = [i for i, c in enumerate(caps) if c["kind"] == "template"][:4]
e1_idx = [i for i, c in enumerate(caps) if c["kind"] == "e1"][:4]
sub_idx = templ_idx + e1_idx
layers_test = [0, 12, 22]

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
    handles = []
    handles.append(blocks[0].register_forward_pre_hook(
        lambda mod, a, kw: (None if (h := replace(a[0] if a else kw["hidden_states"], 0)) is None
                            else ((h, *a[1:]), kw) if a else (a, {**kw, "hidden_states": h})), with_kwargs=True))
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

print("\n== ISO-SELF & SITE SWAPS ON 8 ITEMS (4 template-end, 4 e1-end) ==", flush=True)
stats = defaultdict(lambda: [0, 0])
for i_a in sub_idx:
    i_b = partner[i_a]
    A, B = caps[i_a], caps[i_b]
    pa, qs_a = A["pe"], A["qstart"]
    rows = []
    for l in layers_test:
        va, vb = A["site_vecs"]["pe"][l], B["site_vecs"]["pe"][l]
        rows.append((f"iso_self_pa_{A['kind']}", l, {pa: va}, pa, qs_a, pa))
        rows.append((f"iso_self_tail_{A['kind']}", l, {pa: va}, pa + 1, qs_a, pa))
        rows.append((f"iso_B_pa_{A['kind']}", l, {pa: vb}, pa, qs_a, pa))
        rows.append((f"single_pe1_{A['kind']}", l, {pa + 1: B["site_vecs"]["pe+1"][l]}, None, 0, 0))
        rows.append((f"iso_pe1_{A['kind']}", l, {pa + 1: B["site_vecs"]["pe+1"][l]}, pa + 1, qs_a, pa + 1))
        rows.append((f"single_e1_{A['kind']}", l, {A["e1_end"]: B["site_vecs"]["e1_end"][l]}, None, 0, 0))
    tops = run_batched_interventions(i_a, rows)
    for r, row in enumerate(rows):
        name, l = row[0], row[1]
        hit = (tops[r] in A["ans_toks"]) if "self" in name else (tops[r] in B["ans_toks"])
        stats[(name, l)][0] += int(hit)
        stats[(name, l)][1] += 1
    print(f"Done swap item {i_a} ({A['kind']}, {time.time()-t0:.1f}s)", flush=True)

for l in layers_test:
    print(f"L{l:02d}: " + " | ".join(f"{k}={v[0]}/{v[1]}" for (k, ll), v in sorted(stats.items()) if ll == l), flush=True)
