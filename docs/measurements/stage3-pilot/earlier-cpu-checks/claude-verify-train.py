"""Verify agy's stage 3 claims on TRAIN survivors only (dev and test untouched). Read-only on the repo."""
import json, random, sys, time, collections
import torch
from neuralese import fetch, pins
from neuralese.thoughts import model as M
from neuralese.thoughts.questions import load_questions
from neuralese.thoughts.filters import accepted_names, first_tokens
from neuralese.thoughts.positions import phrase_end

rec = json.load(open(sys.argv[1]))
path = fetch.fetch_pinned(pins.TWOHOP_URL, pins.TWOHOP_SHA256, "TwoHopFact.csv")
qs = {q.uid: q for q in load_questions(path)}  # train + development only
assert all(q.split != "test" for q in qs.values())
def line(p, v): return f"{p} {v.rstrip('.')}.\n"
prefix = {c: "".join(line(qs[u].prompt, qs[u].answer) for u in uids) for c, uids in rec["example_uids"].items()}

pairs, dropped = [], 0
for a, b in rec["pair_uids"]:
    qa, qb = qs[a], qs[b]
    if qa.split != "train":
        continue
    na, nb = accepted_names(qa, prefix[qa.category]), accepted_names(qb, prefix[qb.category])
    if not (na.facts and na.answers and nb.facts and nb.answers):
        dropped += 1; continue
    pairs.append((qa, qb, na, nb))
print("train pairs kept", len(pairs), "dropped", dropped, flush=True)

torch.set_num_threads(8)
import os
DEV = os.environ.get("DEV", "cuda")
NP = int(os.environ.get("NPAIRS", "0"))
if NP: pairs = random.Random(1).sample(pairs, NP)
lm = M.load_model("qwen", "float32", device=DEV)
L = M.n_layers(lm)  # vectors 0..n_blocks
tok = lm.tokenizer
items = []
for qa, qb, na, nb in pairs:
    for q, n in ((qa, na), (qb, nb)):
        p = prefix[q.category] + q.prompt
        items.append((q, n, p, phrase_end(lm, p, q.phrase)))
t0 = time.time()
caps = {}
endtok = collections.Counter(); l_top = collections.Counter()
top3 = [0]*L; top1 = [0]*L; ranks = [[] for _ in range(L)]; ans_last3 = [0]*L; ans_phrase3 = [0]*L
for q, n, p, pos in items:
    c = M.capture(lm, p)
    caps[q.uid] = (c, pos)
    endtok[tok.decode([int(c.input_ids[pos])])] += 1
    ft, at = first_tokens(lm, n.facts), first_tokens(lm, n.answers)
    with torch.no_grad():
        for l in range(L):
            pr = torch.softmax(M.read_out(lm, c.vectors[l, pos]).float(), -1)
            t3 = pr.topk(3).indices.tolist()
            top3[l] += any(t in ft for t in t3); top1[l] += t3[0] in ft
            ans_phrase3[l] += any(t in at for t in t3)
            best = max(float(pr[t]) for t in ft)
            ranks[l].append(int((pr > best).sum()))
            if l == L - 1: l_top[tok.decode([t3[0]])] += 1
            pl = torch.softmax(M.read_out(lm, c.vectors[l, -1]).float(), -1)
            ans_last3[l] += any(t in at for t in pl.topk(3).indices.tolist())
N = len(items)
print(f"captured {N} prompts in {time.time()-t0:.0f}s")
print("phrase_end tokens:", endtok.most_common(12))
print("last layer top-1 at phrase_end:", l_top.most_common(8))
print("layer | fact top3 | fact top1 | median fact rank | answer top3 at phrase_end | answer top3 at last pos")
for l in range(L):
    r = sorted(ranks[l]); print(f"L{l:02d} | {top3[l]}/{N} | {top1[l]}/{N} | {r[len(r)//2]} | {ans_phrase3[l]}/{N} | {ans_last3[l]}/{N}")

# single-position swap at phrase_end, B -> A, on a seeded sample of pairs
rng = random.Random(0); sw = rng.sample(pairs, min(int(os.environ.get("NSWAP", "120")), len(pairs)))
SWL = [int(x) for x in os.environ.get("SWL", "").split(",") if x] or list(range(L-1))
moved = [0]*(L-1); kept = [0]*(L-1)
t0 = time.time()
for qa, qb, na, nb in sw:
    ca, pa = caps[qa.uid]; cb, pb = caps[qb.uid]
    ta, tb = first_tokens(lm, na.answers), first_tokens(lm, nb.answers)
    for l in SWL:
        out = M.run_replaced(lm, prefix[qa.category] + qa.prompt, l, pa, cb.vectors[l, pb])
        t = int(out.argmax()); moved[l] += t in tb; kept[l] += t in ta
print(f"single-position swap, {len(sw)} pairs, {time.time()-t0:.0f}s")
print("layer | moved to B | kept A")
for l in SWL: print(f"L{l:02d} | {moved[l]}/{len(sw)} | {kept[l]}/{len(sw)}")
