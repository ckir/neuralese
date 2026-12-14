"""Check agy's round-1 claims on TRAIN survivors (same seeds as verify_s3.py). CPU."""
import json, random, sys, collections
import torch
torch.set_num_threads(8)
from neuralese import fetch, pins
from neuralese.thoughts import model as M
from neuralese.thoughts.questions import load_questions
from neuralese.thoughts.filters import accepted_names, first_tokens
from neuralese.thoughts.positions import phrase_end
rec = json.load(open(sys.argv[1]))
qs = {q.uid: q for q in load_questions(fetch.fetch_pinned(pins.TWOHOP_URL, pins.TWOHOP_SHA256, "TwoHopFact.csv"))}
line = lambda p, v: f"{p} {v.rstrip('.')}.\n"
pre = {c: "".join(line(qs[u].prompt, qs[u].answer) for u in us) for c, us in rec["example_uids"].items()}
pairs = []
for a, b in rec["pair_uids"]:
    qa, qb = qs[a], qs[b]
    if qa.split != "train": continue
    na, nb = accepted_names(qa, pre[qa.category]), accepted_names(qb, pre[qb.category])
    if na.facts and na.answers and nb.facts and nb.answers: pairs.append((qa, qb, na, nb))
lm = M.load_model("qwen", "float32", device="cpu"); tok = lm.tokenizer
TWO = {"person-birthcity-cntry", "univ-hqcity-cntry"}
# (1) e1-end vs template-end over all 314 train pairs, by tokenizer only: last token of phrase is a template word?
TEMPL = {"born", "located", "capital", "character", "university", "'", "!'"}
kind = collections.Counter()
for qa, qb, _, _ in pairs:
    ends = [tok.decode(tok(q.phrase, add_special_tokens=False).input_ids[-1:]).strip() for q in (qa, qb)]
    k = tuple(e in TEMPL for e in ends); conc = qa.category in TWO
    kind[("both-template" if all(k) else "both-other" if not any(k) else "mixed", "two-cats" if conc else "outside")] += 1
print("phrase-end kinds over train pairs:", dict(kind))
# (2) L00 rank bug: count nonzero softmax probs of read_out(embedding(' born'))
for w in (" born", " located"):
    tid = tok(w, add_special_tokens=False).input_ids[0]
    v = lm.model.get_input_embeddings().weight[tid]
    lo = M.read_out(lm, v).float(); pr = torch.softmax(lo, -1)
    print(f"L00 {w!r}: nonzero probs {int((pr > 0).sum())}, max logit {float(lo.max()):.1f}")
# (3) per-pair swap at L12 on the same 20 pairs as verify_s3.py, with each pair's phrase-end tokens
sub = random.Random(1).sample(pairs, 40); sw = random.Random(0).sample(sub, 20)
caps = {}
for qa, qb, na, nb in sw:
    for q in (qa, qb):
        p = pre[q.category] + q.prompt; pos = phrase_end(lm, p, q.phrase); caps[q.uid] = (M.capture(lm, p), pos)
print("pair | endA | endB | moved@L12")
for i, (qa, qb, na, nb) in enumerate(sw):
    (ca, pa), (cb, pb) = caps[qa.uid], caps[qb.uid]
    out = M.run_replaced(lm, pre[qa.category] + qa.prompt, 12, pa, cb.vectors[12, pb])
    print(i, repr(tok.decode([int(ca.input_ids[pa])])), repr(tok.decode([int(cb.input_ids[pb])])), int(out.argmax()) in first_tokens(lm, nb.answers), qa.category, flush=True)
# (4) one identity-prompt readout: vector of each of the 40 prompts inserted at '?' of a fixed prompt, same layer
ID = "cat -> cat\nseven -> seven\ngreen -> green\n? ->"
ids, _ = M._encode(lm, ID); qpos = [i for i in range(ids.shape[1]) if tok.decode([int(ids[0, i])]).strip() == "?"][-1]
for l in (8, 12, 16, 20):
    hit3 = copy = 0
    for qa, qb, na, nb in sw:
        for q, n in ((qa, na), (qb, nb)):
            c, pos = caps[q.uid]
            pr = torch.softmax(M.run_replaced(lm, ID, l, qpos, c.vectors[l, pos]).float(), -1)
            t3 = pr.topk(3).indices.tolist(); hit3 += any(t in first_tokens(lm, n.facts) for t in t3)
            copy += int(c.input_ids[pos]) in t3
    print(f"identity prompt L{l}: fact in top-3 {hit3}/40, phrase-end token copied into top-3 {copy}/40", flush=True)
