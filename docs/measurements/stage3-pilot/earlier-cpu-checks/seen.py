import json, random, sys
from neuralese import fetch, pins
from neuralese.thoughts.questions import load_questions
from neuralese.thoughts.filters import accepted_names
rec = json.load(open(sys.argv[1]))
qs = {q.uid: q for q in load_questions(fetch.fetch_pinned(pins.TWOHOP_URL, pins.TWOHOP_SHA256, "TwoHopFact.csv"))}
line = lambda p, v: f"{p} {v.rstrip('.')}.\n"
pre = {c: "".join(line(qs[u].prompt, qs[u].answer) for u in us) for c, us in rec["example_uids"].items()}
dev = []
for a, b in rec["pair_uids"]:
    qa, qb = qs[a], qs[b]
    if qa.split != "development": continue
    na, nb = accepted_names(qa, pre[qa.category]), accepted_names(qb, pre[qb.category])
    if na.facts and na.answers and nb.facts and nb.answers: dev.append((qa, qb))
print("dev pairs", len(dev))
CONC = getattr(pins, "CONCENTRATED_CATEGORIES", {"person-birthcity-cntry", "univ-hqcity-cntry"})
by = {}
for p in dev: by.setdefault(p[0].category, []).append(p)
seen = set()
# probe_batched
others = [p for c, ps in sorted(by.items()) if c not in CONC for p in ps]
random.Random(0).shuffle(others)
for p in by["person-birthcity-cntry"][:5] + by["univ-hqcity-cntry"][:4] + others[:7]: seen.add((p[0].uid, p[1].uid))
# probe_fast_qwen
for cat, n in (("person-birthcity-cntry", 2), ("univ-hqcity-cntry", 2), ("novel-author-birthcity", 1), ("capital-cntry-president", 1)):
    for p in by.get(cat, [])[:n]: seen.add((p[0].uid, p[1].uid))
# probe_swap_fast + probe_ultra
for cat in ("person-birthcity-cntry", "univ-hqcity-cntry", "novel-author-birthcity", "capital-cntry-president", "mainchar-novel-author", "person-spouse-birthcntry"):
    for p in by.get(cat, [])[:1]: seen.add((p[0].uid, p[1].uid))
s = sorted(seen)
print("seen pairs", len(s), "outside two", sum(qs[a].category not in CONC for a, b in s))
print(json.dumps(s))
