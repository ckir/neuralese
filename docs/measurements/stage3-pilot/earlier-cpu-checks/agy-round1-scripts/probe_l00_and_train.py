import collections, json, pickle, random, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from neuralese import pins, fetch
from neuralese.thoughts.model import LoadedModel, read_out
from neuralese.thoughts.positions import phrase_end
from neuralese.thoughts.filters import accepted_names, first_tokens
from neuralese.thoughts.questions import load_questions

torch.set_num_threads(4)

t0 = time.perf_counter()
rec = json.load(open("docs/measurements/stage0-gpu/leaks-fixed/count-qwen-36302.json"))
path = fetch.fetch_pinned(pins.TWOHOP_URL, pins.TWOHOP_SHA256, "TwoHopFact.csv")
qs = {q.uid: q for q in load_questions(path)}  # train + dev in file, immediately filter to train below!
assert all(q.split != "test" for q in qs.values())

def line(p, v):
    return f"{p} {v.rstrip('.')}.\n"

prefix = {c: "".join(line(qs[u].prompt, qs[u].answer) for u in uids) for c, uids in rec["example_uids"].items()}

train_pairs = []
dropped = 0
for a, b in rec["pair_uids"]:
    qa, qb = qs[a], qs[b]
    if qa.split != "train":
        continue
    na, nb = accepted_names(qa, prefix[qa.category]), accepted_names(qb, prefix[qb.category])
    if not (na.facts and na.answers and nb.facts and nb.answers):
        dropped += 1
        continue
    train_pairs.append((qa, qb, na, nb))

print(f"train_pairs={len(train_pairs)} dropped={dropped} ({time.perf_counter()-t0:.1f}s)", flush=True)

# Reconstruct Claude's exact samples
sample40 = random.Random(1).sample(train_pairs, 40)
swap20 = random.Random(0).sample(sample40, 20)

model_id, rev = pins.MODELS["qwen"]
mdir = fetch.cache_dir() / "models"
model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=torch.float32, cache_dir=mdir, local_files_only=True).eval()
tok = AutoTokenizer.from_pretrained(model_id, revision=rev, cache_dir=mdir, local_files_only=True)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
lm = LoadedModel(model, tok, model_id, rev, "float32", "cpu")

# Check phrase_end tokens on sample40 (80 prompts)
endtok = collections.Counter()
ranks0 = []
ranks0_by_tok = collections.defaultdict(list)
embed_w = model.model.embed_tokens.weight.detach()

for qa, qb, na, nb in sample40:
    for q, n in ((qa, na), (qb, nb)):
        p = prefix[q.category] + q.prompt
        ids = tok(p, add_special_tokens=False).input_ids
        pos = phrase_end(lm, p, q.phrase)
        tid = ids[pos]
        tstr = tok.decode([tid])
        endtok[tstr] += 1
        ft = first_tokens(lm, n.facts)
        with torch.no_grad():
            pr = torch.softmax(read_out(lm, embed_w[tid]).float(), -1)
        best = max(float(pr[t]) for t in ft)
        rk = int((pr > best).sum())
        ranks0.append(rk)
        ranks0_by_tok[tstr].append((rk, q.category, q.phrase, n.facts[0]))

print("sample40 phrase_end top 12:", endtok.most_common(12))
s_ranks = sorted(ranks0)
print(f"L00 median rank = {s_ranks[len(s_ranks)//2]} (n={len(s_ranks)}, min={s_ranks[0]}, max={s_ranks[-1]})")
for tstr, lst in sorted(ranks0_by_tok.items(), key=lambda kv: -len(kv[1]))[:10]:
    med = sorted(x[0] for x in lst)[len(lst)//2]
    print(f"  tok={tstr!r:12s} n={len(lst):2d} med_rank={med:6d} examples={[x[0] for x in lst[:4]]}")

# Inspect top-20 tokens of read_out(embed(' located')) and read_out(embed(' born'))
for word in [" located", " born", " capital", "'"]:
    tid = tok(word, add_special_tokens=False).input_ids[0]
    with torch.no_grad():
        logits = read_out(lm, embed_w[tid]).float()
    top20 = [tok.decode([i]) for i in logits.topk(20).indices.tolist()]
    print(f"L00 read_out({word!r}) top20: {top20}")

# Inspect swap20 details (phrase end tokens, categories, whether phrase ends on entity)
print("\n=== swap20 breakdown ===")
for idx, (qa, qb, na, nb) in enumerate(swap20):
    pa = prefix[qa.category] + qa.prompt
    pb = prefix[qb.category] + qb.prompt
    ia = tok(pa, add_special_tokens=False).input_ids
    ib = tok(pb, add_special_tokens=False).input_ids
    ea = tok.decode([ia[phrase_end(lm, pa, qa.phrase)]])
    eb = tok.decode([ib[phrase_end(lm, pb, qb.phrase)]])
    print(f"{idx:2d} cat={qa.category:24s} endA={ea!r:10s} endB={eb!r:10s} | phrA={qa.phrase!r} | phrB={qb.phrase!r}")

# Save train_pairs + sample40 + swap20 so future train-only scripts load in <1s
with open("/tmp/agy-neuralese-stage3/train_only.pkl", "wb") as f:
    pickle.dump({"train_pairs": train_pairs, "prefix": prefix, "sample40": sample40, "swap20": swap20}, f)
print("Saved /tmp/agy-neuralese-stage3/train_only.pkl")
