import csv, json, re
from collections import Counter, defaultdict
from pathlib import Path
from neuralese import fetch, pins
from neuralese.thoughts import model as M
from neuralese.thoughts.filters import accepted_names
from neuralese.thoughts.positions import _occurrences, phrase_end
from neuralese.thoughts.questions import load_questions

rec_path = "docs/measurements/stage0-gpu/leaks-fixed/count-qwen-36302.json"
rec = json.load(open(rec_path))
csv_path = fetch.fetch_pinned(pins.TWOHOP_URL, pins.TWOHOP_SHA256, "TwoHopFact.csv")
qs = {q.uid: q for q in load_questions(csv_path) if q.split == "train"}

# Also get r1(e1) e1.value from CSV ONLY for train uids
e1_by_uid = {}
with open(csv_path, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        u = int(row["uid"])
        if u in qs:
            e1_by_uid[u] = (row.get("e1.value", ""), row.get("r1.category", ""), row.get("r2.category", ""))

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

print(f"train pairs: {len(pairs)} ({len(pairs)*2} items)")

from transformers import AutoTokenizer
mid, rev = pins.MODELS["qwen"]
tok = AutoTokenizer.from_pretrained(mid, revision=rev, cache_dir=fetch.cache_dir() / "models", local_files_only=True)

TEMPL = {"born", "located", "capital", "character", "university", "'", "!'"}
cats = Counter()
cat_kinds = defaultdict(Counter)
tail_lens = Counter()
e1_pos_rel = Counter()

for qa, qb, na, nb in pairs:
    for q in (qa, qb):
        cats[q.category] += 1
        p = prefix[q.category] + q.prompt
        enc = tok(p, return_offsets_mapping=True)
        ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        start = _occurrences(p, q.phrase)[0]
        end = start + len(q.phrase)
        pe = [i for i, (s, e) in enumerate(offsets) if e == end and s < e][-1]
        w = tok.decode([ids[pe]]).strip()
        kind = "template" if w in TEMPL else "e1"
        cat_kinds[q.category][kind] += 1
        tail_lens[(len(ids) - 1) - pe] += 1
        e1 = e1_by_uid[q.uid][0]
        idx_e1 = q.phrase.lower().find(e1.lower()) if e1 else -1
        if idx_e1 >= 0:
            after_e1 = q.phrase[idx_e1 + len(e1):].strip()
            e1_pos_rel[(kind, after_e1[:20])] += 1
        else:
            e1_pos_rel[(kind, "NO_MATCH")] += 1

print("Categories:", len(cats))
for c, n in cats.most_common():
    print(f"  {c:30s} n={n:3d} kinds={dict(cat_kinds[c])}")

print("\nTail token counts (last - pe):", sorted(tail_lens.items()))
print("\nSample phrases by (kind, after_e1):")
for k, n in e1_pos_rel.most_common(15):
    print(f"  {k}: {n}")

print("\nOne example prompt/phrase per top-6 categories:")
seen_c = set()
for qa, qb, na, nb in pairs:
    if qa.category not in seen_c:
        seen_c.add(qa.category)
        e1, r1, r2 = e1_by_uid[qa.uid]
        print(f"[{qa.category}] e1={e1!r} | phrase={qa.phrase!r} | prompt={qa.prompt!r} | fact={qa.fact!r} | ans={qa.answer!r}")
    if len(seen_c) >= 10:
        break
