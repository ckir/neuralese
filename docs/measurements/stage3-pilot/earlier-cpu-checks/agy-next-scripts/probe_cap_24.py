import csv, json, os, time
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

mid, rev = pins.MODELS["qwen"]
cache = fetch.cache_dir() / "models"
tok = AutoTokenizer.from_pretrained(mid, revision=rev, cache_dir=cache, local_files_only=True)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

TEMPL = {"born", "located", "capital", "character", "university", "'", "!'"}
pbc, uhc, e1p = [], [], []
for a, b in rec["pair_uids"]:
    if a not in qs or b not in qs:
        continue
    qa, qb = qs[a], qs[b]
    na, nb = accepted_names(qa, prefix[qa.category]), accepted_names(qb, prefix[qb.category])
    if not (na.facts and na.answers and nb.facts and nb.answers):
        continue
    pa_s = prefix[qa.category] + qa.prompt
    pe_a = phrase_end_idx = None
    enc_a = tok(pa_s, return_offsets_mapping=True)
    end_a = _occurrences(pa_s, qa.phrase)[0] + len(qa.phrase)
    pe_a = [j for j, (s, e) in enumerate(enc_a["offset_mapping"]) if e == end_a and s < e][-1]
    wa = tok.decode([enc_a["input_ids"][pe_a]]).strip()
    if qa.category == "person-birthcity-cntry" and len(pbc) < 4:
        pbc.append((qa, qb, na, nb))
    elif qa.category == "univ-hqcity-cntry" and len(uhc) < 4:
        uhc.append((qa, qb, na, nb))
    elif wa not in TEMPL and len(e1p) < 4:
        e1p.append((qa, qb, na, nb))
    if len(pbc) == 4 and len(uhc) == 4 and len(e1p) == 4:
        break

chosen = pbc + uhc + e1p
print(f"Selected {len(chosen)} train pairs ({len(chosen)*2} items) in {time.time()-t0:.1f}s", flush=True)

model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.float32, cache_dir=cache, local_files_only=True)
model.eval()
lm = M.LoadedModel(model, tok, mid, rev, "float32", "cpu")
L = M.n_layers(lm)
blocks = M._blocks(lm.model)
print(f"Model loaded in {time.time()-t0:.1f}s", flush=True)

items, partner, prompts = [], [], []
for k, (qa, qb, na, nb) in enumerate(chosen):
    items += [(qa, na, k), (qb, nb, k)]
    partner += [2 * k + 1, 2 * k]
    prompts += [prefix[qa.category] + qa.prompt, prefix[qb.category] + qb.prompt]

N = len(items)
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
    caps.append(dict(
        uid=q.uid, cat=q.category, fact_str=q.fact, ans_str=q.answer, e1_str=e1, k=k,
        ids=ids[0], ps=ps, pe=pe, e1_end=e1_end, qstart=qstart, last=last, kind=kind,
        site_vecs={pk: torch.empty(L, model.config.hidden_size) for pk in ("e1_end", "pe", "pe+1", "last-1", "last")},
        fact_toks=sorted(first_tokens(lm, n.facts)),
        ans_toks=sorted(first_tokens(lm, n.answers)),
    ))

site_names = ("e1_end", "pe", "pe+1", "last-1", "last")
for b0 in range(0, N, 8):
    t_b = time.time()
    b1 = min(N, b0 + 8)
    enc = tok(prompts[b0:b1], padding=True, padding_side="left", return_tensors="pt")
    b_ids, b_mask = enc["input_ids"], enc["attention_mask"]
    b_pos = (b_mask.cumsum(-1) - 1).clamp(min=0)
    pads = [int((b_mask[bi] == 0).sum()) for bi in range(b1 - b0)]
    pos_idx_mat = {
        pk: torch.tensor([
            pads[bi] + {"e1_end": caps[b0+bi]["e1_end"], "pe": caps[b0+bi]["pe"],
                        "pe+1": min(caps[b0+bi]["pe"]+1, caps[b0+bi]["last"]),
                        "last-1": max(caps[b0+bi]["pe"], caps[b0+bi]["last"]-1),
                        "last": caps[b0+bi]["last"]}[pk]
            for bi in range(b1 - b0)
        ])
        for pk in site_names
    }
    row_ar = torch.arange(b1 - b0)
    def store_layer(l_idx, tensor):
        for pk, pidx in pos_idx_mat.items():
            vecs = tensor[row_ar, pidx].detach().cpu()
            for bi in range(b1 - b0):
                caps[b0 + bi]["site_vecs"][pk][l_idx] = vecs[bi]
    handles = [blocks[0].register_forward_pre_hook(
        lambda mod, a, kw: store_layer(0, a[0] if a else kw["hidden_states"]), with_kwargs=True)]
    for j, blk in enumerate(blocks):
        handles.append(blk.register_forward_hook(lambda mod, a, o, j=j: store_layer(j + 1, o)))
    try:
        with torch.no_grad():
            h_last = lm.model.model(input_ids=b_ids, attention_mask=b_mask, position_ids=b_pos, use_cache=False).last_hidden_state[:, -1]
            logits_last = lm.model.lm_head(h_last)
    finally:
        for hd in handles:
            hd.remove()
    for bi in range(b1 - b0):
        caps[b0 + bi]["top_last"] = int(logits_last[bi].argmax())
    print(f"Batch {b0}:{b1} captured in {time.time()-t_b:.1f}s (S={b_ids.shape[1]})", flush=True)

torch.save(dict(caps=caps, partner=partner), "/tmp/agy-neuralese-stage3-next/sites_24.pt")
print("Saved sites_24.pt", flush=True)

bycat = defaultdict(list)
for i, c in enumerate(caps):
    bycat[c["cat"]].append(i)

print("\n== READOUT BY SITE ON 24 TRAIN ITEMS (template=16, e1=8) ==", flush=True)
for pk in site_names:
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
