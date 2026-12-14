"""Stage 3 TRAIN-ONLY pilot (throwaway spike, owner yes 2026-12-14). Never reads development or test questions.

Modes (run from any dir, python -I):
  pilot.py capture RECORD OUT_DIR [--device cuda:0]          -> OUT_DIR/caps.pt
  pilot.py readout RECORD OUT_DIR [--device cuda:0]          -> OUT_DIR/readout.pt
  pilot.py swap    RECORD OUT_DIR --shard I --nshards N [--device cuda:I] -> OUT_DIR/swap-I.pt
  pilot.py report  RECORD OUT_DIR                            -> stdout (CPU)
Env: PILOT_PAIRS=n (first n train pairs, smoke test), PILOT_LAYERS=0,12 (swap layers subset).
"""

import argparse
import hashlib
import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path
import os

import torch

from neuralese import fetch, pins
from neuralese.scoring.compare import compare
from neuralese.scoring.controls import random_direction_like
from neuralese.thoughts import model as M
from neuralese.thoughts.filters import accepted_names, first_tokens
from neuralese.thoughts.positions import _occurrences, phrase_end
from neuralese.thoughts.questions import load_questions

TWO = {"person-birthcity-cntry", "univ-hqcity-cntry"}
TEMPL = {"born", "located", "capital", "character", "university", "'", "!'"}
K_RANDOM = 256
SPAN_MAX = 16
READOUTS = ("raw", "catcen")
POSKINDS = ("pe", "last")


def seed_of(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def setup(record: str):
    rec = json.load(open(record))
    qs = {q.uid: q for q in load_questions(fetch.fetch_pinned(pins.TWOHOP_URL, pins.TWOHOP_SHA256, "TwoHopFact.csv"))}
    assert all(q.split != "test" for q in qs.values())
    line = lambda p, v: f"{p} {v.rstrip('.')}.\n"  # noqa: E731  (examples._line)
    prefix = {c: "".join(line(qs[u].prompt, qs[u].answer) for u in us) for c, us in rec["example_uids"].items()}
    pairs = []
    for a, b in rec["pair_uids"]:
        qa, qb = qs[a], qs[b]
        if qa.split != "train" or qb.split != "train":
            continue  # TRAIN ONLY: development and test are never touched here
        na, nb = accepted_names(qa, prefix[qa.category]), accepted_names(qb, prefix[qb.category])
        if na.facts and na.answers and nb.facts and nb.answers:
            pairs.append((qa, qb, na, nb))
    n = int(os.environ.get("PILOT_PAIRS", "0"))
    if n:
        pairs = pairs[:n]
    return rec, qs, prefix, pairs


def load(device: str):
    kind = "cuda" if device.startswith("cuda") else "cpu"
    if kind == "cuda":
        torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    lm = M.load_model("qwen", "float32", device=kind)
    return lm


def items_of(pairs):
    """Every pair member once, in a fixed order; partner index alongside."""
    items, partner = [], []
    for k, (qa, qb, na, nb) in enumerate(pairs):
        items += [(qa, na, k), (qb, nb, k)]
        partner += [2 * k + 1, 2 * k]
    return items, partner


def positions(lm, prompt: str, phrase: str, prefix_len: int):
    ids, offsets = M._encode(lm, prompt)
    pe = phrase_end(lm, prompt, phrase)
    start = _occurrences(prompt, phrase)[0]
    ps = min(i for i, (s, e) in enumerate(offsets) if e > start and s < e)
    qstart = min(i for i, (s, e) in enumerate(offsets) if s >= prefix_len and s < e)
    return ids[0], ps, pe, qstart, ids.shape[1] - 1


# ---------------------------------------------------------------- capture
def do_capture(args):
    rec, qs, prefix, pairs = setup(args.record)
    lm = load(args.device)
    tok = lm.tokenizer
    items, partner = items_of(pairs)
    out = {}
    t0 = time.time()
    for q, n, k in items:
        p = prefix[q.category] + q.prompt
        ids, ps, pe, qstart, last = positions(lm, p, q.phrase, len(prefix[q.category]))
        # position check (spec): the chosen token decodes to the end of the phrase
        assert q.phrase.lower().endswith(tok.decode([int(ids[pe])]).strip().lower()[-3:]), (q.uid, q.phrase)
        c = M.capture(lm, p)
        lo = max(ps, pe - SPAN_MAX + 1)
        out[q.uid] = dict(
            ids=c.input_ids.cpu(), ps=ps, pe=pe, qstart=qstart, last=last, span_lo=lo,
            span=c.vectors[:, lo : pe + 1].cpu(), lastv=c.vectors[:, last].cpu(),
            top_last=int(c.logits_last.argmax()),
        )
    meta = dict(n_items=len(items), seconds=time.time() - t0, gpu=M.gpu_report(lm))
    torch.save(dict(caps=out, meta=meta), Path(args.out) / "caps.pt")
    print(json.dumps(meta), flush=True)


# ---------------------------------------------------------------- readout
def do_readout(args):
    rec, qs, prefix, pairs = setup(args.record)
    lm = load(args.device)
    dev = lm.model.device
    caps = torch.load(Path(args.out) / "caps.pt")["caps"]
    items, partner = items_of(pairs)
    N = len(items)
    L = M.n_layers(lm)
    fact = [sorted(first_tokens(lm, n.facts)) for q, n, k in items]
    ans = [sorted(first_tokens(lm, n.answers)) for q, n, k in items]
    pair_of = torch.tensor([k for q, n, k in items])
    cats = [q.category for q, n, k in items]
    # exclusion for the unrelated pool: same pair, or shares a fact first token
    pl = pair_of.tolist()
    fs = [set(f) for f in fact]
    excl = torch.tensor([[pl[i] == pl[j] or bool(fs[i] & fs[j]) for i in range(N)] for j in range(N)]).to(dev)
    W = 6 + max(len(f) for f in fact) * 2 + max(len(a) for a in ans) * 2
    res = {}
    t0 = time.time()
    for l in range(L):
        for pk in POSKINDS:
            X = torch.stack([caps[q.uid]["span"][l, -1] if pk == "pe" else caps[q.uid]["lastv"][l] for q, n, k in items]).to(dev)
            # leave-pair-out category means (fallback: global leave-pair-out mean when < 4 other prompts in category)
            bycat = defaultdict(list)
            for i, c in enumerate(cats):
                bycat[c].append(i)
            Mi = torch.empty_like(X)
            src = []
            for i in range(N):
                same = [j for j in bycat[cats[i]] if pair_of[j] != pair_of[i]]
                if len(same) >= 4:
                    Mi[i] = X[same].mean(0); src.append("cat")
                else:
                    others = [j for j in range(N) if pair_of[j] != pair_of[i]]
                    Mi[i] = X[others].mean(0); src.append("global")
            for ro in READOUTS:
                V = X if ro == "raw" else X - Mi
                logits = M.read_out(lm, V).float()  # [N, vocab]
                probs = torch.softmax(logits, -1)
                g = torch.Generator().manual_seed(seed_of("pool", l, pk, ro))
                idx = torch.randint(N, (K_RANDOM,), generator=g)
                R = random_direction_like(V[idx.to(dev)].cpu(), generator=g).to(dev)
                pr_rand = torch.softmax(M.read_out(lm, R).float(), -1)  # [K, vocab]
                # per-item random statement vector (same seed is reused by the swap phase): raw-space, B's norm
                rs = torch.stack([
                    random_direction_like(X[i : i + 1].cpu(), generator=torch.Generator().manual_seed(seed_of(items[i][0].uid, l, pk)))[0]
                    for i in range(N)
                ]).to(dev)
                rs_read = rs if ro == "raw" else rs - Mi
                pr_rs = torch.softmax(M.read_out(lm, rs_read).float(), -1)
                top3 = probs.topk(3).indices  # [N,3]
                rs_top3 = pr_rs.topk(3).indices
                cand = torch.full((N, W), -1, dtype=torch.long)
                for i in range(N):
                    c = list(dict.fromkeys(top3[i].tolist() + rs_top3[i].tolist() + fact[i] + fact[partner[i]] + ans[i] + ans[partner[i]]))
                    cand[i, : len(c)] = torch.tensor(c[:W])
                cand = cand.to(dev)
                safe = cand.clamp_min(0)
                pool_u = probs[:, safe.reshape(-1)].reshape(N, N, W)  # [j, i, w]
                pool_u = pool_u.masked_fill(excl[:, :, None], float("nan"))
                lvl_u = torch.nanquantile(pool_u, 0.99, dim=0)  # [i, w]
                lvl_r = torch.quantile(pr_rand[:, safe.reshape(-1)].reshape(K_RANDOM, N, W), 0.99, dim=0)
                level = torch.maximum(lvl_u.nan_to_num(0.0), lvl_r)
                lv = {}
                for i in range(N):
                    lv[i] = {int(t): float(level[i, w]) for w, t in enumerate(cand[i].tolist()) if t >= 0}
                r = {}
                for i in range(N):
                    lo_i = logits[i]
                    def rk(ts):
                        return min(int((lo_i >= lo_i[t]).sum()) - 1 for t in ts)  # pessimistic on ties
                    printed = [int(t) for t in top3[i].tolist() if float(probs[i, t]) > lv[i][int(t)]]
                    f_rank, p_rank = rk(fact[i]), rk(fact[partner[i]])
                    found = any(t in fact[i] for t in printed) and not p_rank < f_rank
                    rs_printed = [int(t) for t in rs_top3[i].tolist() if float(pr_rs[i, t]) > lv[i][int(t)]]
                    r[i] = dict(
                        printed=printed, top3=top3[i].tolist(), found=found,
                        found1=int(top3[i, 0]) in printed and int(top3[i, 0]) in fact[i] and not p_rank < f_rank,
                        fact_rank=f_rank, partner_found=any(t in fact[partner[i]] for t in printed),
                        answer_named=any(t in ans[i] for t in printed),
                        rand_found=any(t in fact[i] for t in rs_printed),
                        rand_answer=any(t in ans[i] for t in rs_printed),
                        centre=src[i],
                    )
                res[(l, pk, ro)] = r
        print(f"readout layer {l} done {time.time()-t0:.0f}s", flush=True)
    torch.save(dict(res=res, fact=fact, ans=ans, uids=[q.uid for q, n, k in items], partner=partner,
                    seconds=time.time() - t0, gpu=M.gpu_report(lm)), Path(args.out) / "readout.pt")


# ---------------------------------------------------------------- swap
def choose_c(items, fact, ans, i_a, i_b):
    """Unrelated question C for A<-B: same category first, else any train item; fact and answer first tokens differ from A's and B's."""
    qa = items[i_a][0]
    bad = set(fact[i_a]) | set(fact[i_b])
    bada = set(ans[i_a]) | set(ans[i_b])
    ok = [j for j in range(len(items)) if j not in (i_a, i_b) and not set(fact[j]) & bad and not set(ans[j]) & bada]
    same = [j for j in ok if items[j][0].category == qa.category]
    pool = same or ok
    return random.Random(seed_of("C", qa.uid, items[i_b][0].uid)).choice(pool), bool(same)


def do_swap(args):
    rec, qs, prefix, pairs = setup(args.record)
    lm = load(args.device)
    dev = lm.model.device
    caps = torch.load(Path(args.out) / "caps.pt")["caps"]
    items, partner = items_of(pairs)
    N = len(items)
    L = M.n_layers(lm)
    layers = [int(x) for x in os.environ.get("PILOT_LAYERS", "").split(",") if x] or list(range(L - 1))
    fact = [sorted(first_tokens(lm, n.facts)) for q, n, k in items]
    ans = [sorted(first_tokens(lm, n.answers)) for q, n, k in items]
    blocks = M._blocks(lm.model)
    base = lm.model.model
    out = {}
    t0 = time.time()
    for i_a in range(N):
        if i_a % args.nshards != args.shard:
            continue
        i_b = partner[i_a]
        i_c, c_same = choose_c(items, fact, ans, i_a, i_b)
        A, B, C = (caps[items[i][0].uid] for i in (i_a, i_b, i_c))
        S = len(A["ids"])
        pa, qs_a = A["pe"], A["qstart"]
        rows = []  # (variant, layer, {pos: vec}, isolate)
        rows.append(("none", -1, {}, False))
        rows.append(("none-iso-mask", -1, {}, None))  # explicit causal mask, no isolation: sanity vs captured top
        k_tail = min(A["pe"] - A["ps"], B["pe"] - B["ps"], C["pe"] - C["ps"], SPAN_MAX - 1) + 1
        kb = min(A["pe"] - A["ps"], B["pe"] - B["ps"], SPAN_MAX - 1) + 1
        equal_len = (A["pe"] - A["ps"]) == (B["pe"] - B["ps"])
        for l in layers:
            vb, vc, va = B["span"][l, -1], C["span"][l, -1], A["span"][l, -1]
            vr = random_direction_like(vb[None], generator=torch.Generator().manual_seed(seed_of(items[i_b][0].uid, l, "pe")))[0]
            rows += [
                ("single-B", l, {pa: vb}, False), ("single-C", l, {pa: vc}, False), ("single-R", l, {pa: vr}, False),
                ("iso-B", l, {pa: vb}, True), ("iso-C", l, {pa: vc}, True), ("iso-R", l, {pa: vr}, True),
                ("iso-self", l, {pa: va}, True),
                ("all-B", l, {pa - t: B["span"][l, -1 - t] for t in range(kb)}, False),
                ("all-C", l, {pa - t: C["span"][l, -1 - t] for t in range(min(kb, k_tail))}, False),
            ]
        res = []
        for start in range(0, len(rows), args.chunk):
            chunk = rows[start : start + args.chunk]
            R = len(chunk)
            ids = A["ids"][None].repeat(R, 1).to(dev)
            causal = torch.ones(S, S, dtype=torch.bool, device=dev).tril()
            rep_layer = torch.tensor([c[1] for c in chunk])

            def masks_for(block_j):
                m = causal[None, None].repeat(R, 1, 1, 1)
                for r, (_, l, _, iso) in enumerate(chunk):
                    if iso and block_j >= l:
                        m[r, 0, pa:, qs_a:pa] = False
                return m

            use_mask = any(c[3] is not False for c in chunk)

            def replace(hidden, layer):
                rr = (rep_layer == layer).nonzero().flatten().tolist()
                if not rr:
                    return None
                h = hidden.clone()
                for r in rr:
                    for pos, v in chunk[r][2].items():
                        h[r, pos] = v.to(h.device, h.dtype)
                return h

            handles = []
            handles.append(blocks[0].register_forward_pre_hook(
                lambda mod, a, kw: (None if (h := replace(a[0] if a else kw["hidden_states"], 0)) is None
                                    else ((h, *a[1:]), kw) if a else (a, {**kw, "hidden_states": h})), with_kwargs=True))
            for j, blk in enumerate(blocks):
                handles.append(blk.register_forward_hook(lambda mod, a, o, j=j: replace(o, j + 1)))
                if use_mask:
                    handles.append(blk.self_attn.register_forward_pre_hook(
                        lambda mod, a, kw, j=j: (a, {**kw, "attention_mask": masks_for(j)}), with_kwargs=True))
            try:
                with torch.no_grad():
                    h = base(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
                    logits = lm.model.lm_head(h).float()
            finally:
                for hd in handles:
                    hd.remove()
            for r, row in enumerate(chunk):
                top5 = logits[r].topk(5).indices.tolist()
                res.append(dict(variant=row[0], layer=row[1], top5=top5,
                                movedB=top5[0] in ans[i_b], keptA=top5[0] in ans[i_a], movedC=top5[0] in ans[i_c]))
        out[items[i_a][0].uid] = dict(b=items[i_b][0].uid, c=items[i_c][0].uid, c_same_cat=c_same, equal_len=equal_len,
                                      captured_top=A["top_last"], rows=res)
        print(f"swap item {i_a} done {time.time()-t0:.0f}s", flush=True)
    torch.save(dict(out=out, seconds=time.time() - t0, gpu=M.gpu_report(lm), layers=layers), Path(args.out) / f"swap-{args.shard}.pt")


# ---------------------------------------------------------------- report
def do_report(args):
    rec, qs, prefix, pairs = setup(args.record)
    d = Path(args.out)
    rd = torch.load(d / "readout.pt")
    res, fact, ans, uids, partner = rd["res"], rd["fact"], rd["ans"], rd["uids"], rd["partner"]
    idx = {u: i for i, u in enumerate(uids)}
    sw = {}
    for f in sorted(d.glob("swap-*.pt")):
        sw.update(torch.load(f)["out"])
    from transformers import AutoTokenizer  # noqa: F401  (tokeniser only via caps ids)
    caps = torch.load(d / "caps.pt")["caps"]
    cat = {qa.uid: qa.category for qa, qb, na, nb in pairs} | {qb.uid: qb.category for qa, qb, na, nb in pairs}
    # phrase-end kind: e1-end vs template-end, from the decoded phrase-end token
    from neuralese.thoughts import model as _M  # noqa: F401
    tok = None
    try:
        from transformers import AutoTokenizer as AT
        mid, rev = pins.MODELS["qwen"]
        tok = AT.from_pretrained(mid, revision=rev, cache_dir=fetch.cache_dir() / "models")
    except Exception as e:  # noqa: BLE001
        print("no tokenizer:", e)
    kind = {}
    for u, c in caps.items():
        w = tok.decode([int(c["ids"][c["pe"]])]).strip() if tok else "?"
        kind[u] = "template" if w in TEMPL else "e1"
    strata = {
        "all": lambda u: True,
        "outside2": lambda u: cat[u] not in TWO,
        "two-cats": lambda u: cat[u] in TWO,
        "template-end": lambda u: kind[u] == "template",
        "e1-end": lambda u: kind[u] == "e1",
    }
    L = max(k[0] for k in res) + 1
    print("== FOUND (statement names own middle fact), rate per stratum; ctrl = random statement; leak = names own answer")
    for pk in POSKINDS:
        for ro in READOUTS:
            print(f"-- position {pk}, readout {ro}")
            for l in range(L):
                r = res[(l, pk, ro)]
                parts = []
                for s, f in strata.items():
                    us = [u for u in uids if f(u)]
                    if not us:
                        continue
                    fr = sum(r[idx[u]]["found"] for u in us) / len(us)
                    parts.append(f"{s} {fr:.2f}")
                us = uids
                ctrl = sum(r[idx[u]]["rand_found"] for u in us) / len(us)
                leak = sum(r[idx[u]]["answer_named"] for u in us) / len(us)
                medr = statistics.median(r[idx[u]]["fact_rank"] for u in us)
                print(f"L{l:02d} " + " | ".join(parts) + f" | ctrl {ctrl:.2f} | leak {leak:.2f} | med fact rank {medr}")
    if not sw:
        print("no swap results"); return
    print("== SWAP: moved-to-B rate per variant/layer/stratum (A receives B); controls C and R; iso-self keptA")
    layers = sorted({row["layer"] for v in sw.values() for row in v["rows"] if row["layer"] >= 0})
    assert layers[0] == 0, "the input layer (0) must be among the swap layers: it is the baseline"
    sanity = sum(next(r for r in v["rows"] if r["variant"] == "none")["top5"][0] == v["captured_top"] for v in sw.values())
    sanity2 = sum(next(r for r in v["rows"] if r["variant"] == "none-iso-mask")["top5"][0] == v["captured_top"] for v in sw.values())
    print(f"sanity: unhooked top == captured top {sanity}/{len(sw)}; explicit-mask top == captured {sanity2}/{len(sw)}")
    def get(v, variant, l):
        return next(r for r in v["rows"] if r["variant"] == variant and r["layer"] == l)
    for variant in ("single", "iso", "all"):
        print(f"-- {variant}")
        for l in layers:
            parts = []
            for s, f in strata.items():
                us = [u for u in sw if f(u)]
                if not us:
                    continue
                mb = sum(get(sw[u], f"{variant}-B", l)["movedB"] for u in us) / len(us)
                parts.append(f"{s} {mb:.2f}")
            us = list(sw)
            mc = sum(get(sw[u], f"{variant}-C", l)["movedB"] for u in us) / len(us)
            ka = sum(get(sw[u], f"{variant}-B", l)["keptA"] for u in us) / len(us)
            extra = ""
            if variant != "all":
                extra += f" | R movedB {sum(get(sw[u], f'{variant}-R', l)['movedB'] for u in us)/len(us):.2f}"
            if variant == "iso":
                extra += f" | self keptA {sum(get(sw[u], 'iso-self', l)['keptA'] for u in us)/len(us):.2f}"
            if variant == "all":
                eq = [u for u in us if sw[u]["equal_len"]]
                if eq:
                    extra += f" | equal-len n={len(eq)} {sum(get(sw[u], 'all-B', l)['movedB'] for u in eq)/len(eq):.2f}"
            print(f"L{l:02d} B " + " | ".join(parts) + f" | C movedB {mc:.2f} | keptA {ka:.2f}" + extra)
    print("== HEADLINE CANDIDATES: Swapped = statement(B vector) names B's fact AND answer moves to B; at pe")
    print("   control per item = the higher-mean of C (C's statement names B's fact and C-swap moves to B) and R (same with random)")
    found_any = []
    for variant in ("single", "iso", "all"):
        for ro in READOUTS:
            for l in layers:
                r = res[(l, "pe", ro)]
                rows = {}
                for s in ("all", "outside2"):
                    us = [u for u in sw if strata[s](u)]
                    if variant == "all" and l == 0:
                        continue
                    a = [float(r[idx[sw[u]["b"]]]["found"] and get(sw[u], f"{variant}-B", l)["movedB"]) for u in us]
                    cC = [float(any(t in fact[idx[sw[u]["b"]]] for t in r[idx[sw[u]["c"]]]["printed"]) and get(sw[u], f"{variant}-C", l)["movedB"]) for u in us]
                    cR = ([float(r[idx[sw[u]["b"]]]["rand_found"] and get(sw[u], f"{variant}-R", l)["movedB"]) for u in us]
                          if variant != "all" else [0.0] * len(us))
                    ctrl = cC if sum(cC) >= sum(cR) else cR
                    a0 = [float(res[(0, "pe", ro)][idx[sw[u]["b"]]]["found"] and get(sw[u], f"{'single' if variant == 'all' else variant}-B", 0)["movedB"]) for u in us]
                    vc = compare("control", "control", a, ctrl, deterministic=True)
                    v0 = compare("input layer", "baseline", a, a0, deterministic=True)
                    lk = compare("answer leak", "control", [float(r[idx[sw[u]["b"]]]["answer_named"]) for u in us],
                                 [float(r[idx[sw[u]["b"]]]["rand_answer"]) for u in us], deterministic=True)
                    rows[s] = (vc, v0, lk.translator, lk.passed, len(us))
                if not rows:
                    continue
                ok = all(v[0].passed and v[1].passed for v in rows.values()) and not rows["all"][3]
                a_all = rows["all"][0]
                line = (f"{variant:6s} {ro:6s} L{l:02d} swapped {a_all.translator:.3f} ctrl {a_all.other:.3f} "
                        f"margin {a_all.margin:+.3f} (noise {a_all.item_figure:.3f}) | outside2 margin {rows['outside2'][0].margin:+.3f} "
                        f"(noise {rows['outside2'][0].item_figure:.3f}) | vs L0 all {rows['all'][1].margin:+.3f} | leak {rows['all'][2]:.2f}"
                        + ("  <== PASSES train bar" if ok else ""))
                if a_all.translator > 0:
                    print(line)
                if ok:
                    found_any.append(line)
    print("== STOP GATE:", "CANDIDATES EXIST (owner decides next)" if found_any else "NO CANDIDATE passes on train -> STOP, report to owner")
    for x in found_any:
        print(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("capture", "readout", "swap", "report"))
    ap.add_argument("record")
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=64)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    {"capture": do_capture, "readout": do_readout, "swap": do_swap, "report": do_report}[args.mode](args)


if __name__ == "__main__":
    main()
