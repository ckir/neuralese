"""Probe gentler 'knows the answer' rules on a small development sample. Read-only on the project."""
import json, random, sys, torch
from neuralese import fetch
from neuralese.thoughts.model import load_model
from neuralese.thoughts.questions import load_questions, fact_names, sample
from neuralese.thoughts.filters import first_tokens

key, n = sys.argv[1], int(sys.argv[2])
lm = load_model(key, "float32"); tok = lm.tokenizer
qs = load_questions(fetch.cache_dir() / "TwoHopFact.csv")
by_cat = {}
for q in qs: by_cat.setdefault(q.category, []).append(q)
picked = sample(qs, n, seed=1)
rng = random.Random(0)

def rank(prompt, accepted):
    ids = tok(prompt, return_tensors="pt")
    with torch.no_grad(): logits = lm.model(**ids).logits[0, -1].float()
    order = torch.argsort(logits, descending=True)
    pos = {int(t): i for i, t in enumerate(order[:200].tolist())}
    return min((pos.get(a, 999) for a in accepted), default=999)

def shots(q, field, answer_of):
    others = [o for o in by_cat[q.category] if o.fact_id != q.fact_id and o.answer != q.answer]
    chosen = rng.sample(others, 3)
    return "".join(f"{getattr(o, field)} {answer_of(o)}.\n" for o in chosen)

rows = []
for q in picked:
    strict = lambda names: {t for t in first_tokens(lm, [x for x in names if len(x) > 3])}
    a_ans, a_fact = strict(q.answer_aliases) or first_tokens(lm, list(q.answer_aliases)), strict(fact_names(q)) or first_tokens(lm, list(fact_names(q)))
    r = {"uid": q.uid, "cat": q.category,
         "two_bare": rank(q.prompt, a_ans), "s1_bare": rank(q.step1_prompt, a_fact), "s2_bare": rank(q.step2_prompt, a_ans),
         "two_shot": rank(shots(q, "prompt", lambda o: o.answer) + q.prompt, a_ans),
         "s1_shot": rank(shots(q, "step1_prompt", lambda o: o.fact) + q.step1_prompt, a_fact),
         "s2_shot": rank(shots(q, "step2_prompt", lambda o: o.answer) + q.step2_prompt, a_ans)}
    rows.append(r); print(json.dumps(r), flush=True)

def share(f): return round(sum(1 for r in rows if f(r)) / len(rows), 3)
for mode in ("bare", "shot"):
    for k in (1, 5):
        print(f"SUMMARY {key} n={len(rows)} {mode} top{k}: two={share(lambda r: r['two_'+mode] < k)} s1={share(lambda r: r['s1_'+mode] < k)} s2={share(lambda r: r['s2_'+mode] < k)} all3={share(lambda r: max(r['two_'+mode], r['s1_'+mode], r['s2_'+mode]) < k)} steps_only={share(lambda r: max(r['s1_'+mode], r['s2_'+mode]) < k)}")
