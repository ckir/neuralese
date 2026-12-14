"""Development pairs whose question text agy printed (probe_structure_and_tiny_qwen.py: first pair of each of the
first 8 development categories, in the record's pair order). Prints uids only, and which are already in seen-out.txt."""
import json, sys
from neuralese import fetch, pins
from neuralese.thoughts.questions import load_questions
from neuralese.thoughts.filters import accepted_names
rec = json.load(open(sys.argv[1])); seen = {tuple(p) for p in json.loads(open(sys.argv[2]).read().splitlines()[-1])}
qs = {q.uid: q for q in load_questions(fetch.fetch_pinned(pins.TWOHOP_URL, pins.TWOHOP_SHA256, "TwoHopFact.csv"))}
line = lambda p, v: f"{p} {v.rstrip('.')}.\n"
pre = {c: "".join(line(qs[u].prompt, qs[u].answer) for u in us) for c, us in rec["example_uids"].items()}
dev = []
for a, b in rec["pair_uids"]:
    qa, qb = qs[a], qs[b]
    if qa.split != "development": continue
    na, nb = accepted_names(qa, pre[qa.category]), accepted_names(qb, pre[qb.category])
    if na.facts and na.answers and nb.facts and nb.answers: dev.append((qa.uid, qb.uid, qa.category))
cats, text = set(), []
for a, b, c in dev:
    if c not in cats:
        cats.add(c); text.append((a, b))
    if len(cats) >= 8: break
extra = [p for p in text if p not in seen]
print("text printed:", len(text), "pairs; not already in seen-out.txt:", len(extra), json.dumps(extra))
