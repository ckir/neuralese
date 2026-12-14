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
model.eval()
lm = M.LoadedModel(model, tok, mid, rev, "float32", "cpu")
print(f"Loaded in {time.time()-t0:.1f}s", flush=True)

TEMPL = {"born", "located", "capital", "character", "university", "'", "!'"}
items, partner = [], []
for k, (qa, qb, na, nb) in enumerate(swap20):
    items += [(qa, na, k), (qb, nb, k)]
    partner += [2 * k + 1, 2 * k]

N = len(items)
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
    pos_map = {
        "e1_end": e1_end,
        "pe": pe,
        "pe+1": min(pe + 1, last),
        "last-1": max(pe, last - 1),
        "last": last,
    }
    site_vecs = {pk: c.vectors[:, pos].clone() for pk, pos in pos_map.items()}  # [29, 1536]
    caps.append(dict(
        uid=q.uid, cat=q.category, fact_str=q.fact, ans_str=q.answer, k=k,
        ids=c.input_ids, ps=ps, pe=pe, e1_end=e1_end, qstart=qstart, last=last,
        kind=kind, site_vecs=site_vecs, top_last=int(c.logits_last.argmax()),
        fact_toks=sorted(first_tokens(lm, n.facts)),
        ans_toks=sorted(first_tokens(lm, n.answers)),
    ))
    if (i + 1) % 10 == 0:
        print(f"Captured {i+1}/{N} ({time.time()-t0:.1f}s)", flush=True)

torch.save(dict(caps=caps, partner=partner), "/tmp/agy-neuralese-stage3-next/swap20_sites.pt")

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
