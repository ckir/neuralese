"""Development-only diagnostic: bare prompts, clean aliases, well-known (low id) facts vs random."""
import collections, json, sys
from neuralese import fetch
from neuralese.thoughts.model import load_model, top_next_tokens
from neuralese.thoughts.questions import load_questions, fact_names, sample
from neuralese.thoughts.filters import first_tokens

key, groups = sys.argv[1], sys.argv[2].split(",")
lm = load_model(key, "float32"); tok = lm.tokenizer
qs = load_questions(fetch.cache_dir() / "TwoHopFact.csv")
def qnum(q):
    try: return int(q.fact_id.lstrip("Q"))
    except ValueError: return 10**12
low, seen = [], collections.Counter()
for q in sorted(qs, key=lambda q: (qnum(q), q.uid)):
    if seen[q.fact_id] < 2 and seen["cat:" + q.category] < 12:
        low.append(q); seen[q.fact_id] += 1; seen["cat:" + q.category] += 1
    if len(low) == 100: break
sets = {"low": low, "random": sample(qs, 100, seed=2)}
clean = lambda names: [n for n in names if len(n) > 3] or list(names)
for g in groups:
    group = sets[g]
    preds = {}
    for name, prompts in (("two", [q.prompt for q in group]), ("s1", [q.step1_prompt for q in group]),
                          ("s1named", [q.step1_prompt + " named" for q in group]), ("s2", [q.step2_prompt for q in group])):
        preds[name] = top_next_tokens(lm, prompts)
    modal = {}
    for q, t in zip(group, preds["two"]): modal.setdefault(q.category, collections.Counter())[t] += 1
    rows = []
    for i, q in enumerate(group):
        a_ans, a_fact = first_tokens(lm, clean(q.answer_aliases)), first_tokens(lm, clean(fact_names(q)))
        top_cat, n_cat = modal[q.category].most_common(1)[0]
        r = {"uid": q.uid, "cat": q.category, "fact": q.fact, "answer": q.answer,
             "two": preds["two"][i] in a_ans, "s1": preds["s1"][i] in a_fact, "s1named": preds["s1named"][i] in a_fact, "s2": preds["s2"][i] in a_ans,
             "two_is_category_modal": preds["two"][i] == top_cat and n_cat > 1,
             "pred": [tok.decode([preds[k][i]]) for k in ("two", "s1", "s1named", "s2")]}
        rows.append(r); print(json.dumps(r), flush=True)
    sh = lambda f: sum(1 for r in rows if f(r))
    print(f"SUMMARY {key} {g} n={len(rows)} two={sh(lambda r: r['two'])} s1={sh(lambda r: r['s1'])} s1named={sh(lambda r: r['s1named'])} s2={sh(lambda r: r['s2'])} "
          f"all3_bare={sh(lambda r: r['two'] and r['s1'] and r['s2'])} all3_named={sh(lambda r: r['two'] and r['s1named'] and r['s2'])} "
          f"all3_named_not_modal={sh(lambda r: r['two'] and r['s1named'] and r['s2'] and not r['two_is_category_modal'])} two_and_s2={sh(lambda r: r['two'] and r['s2'])}", flush=True)
