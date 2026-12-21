"""Can a simple prefill recover a faithful digit readout from chatty JUDGE
models? (rgb 2026-11-29: "burn the GPU a bit if a simple heuristic pulls more
faithfulness out of the chattier models"; predictions Q1-Q5 in to_try.md.)

Per model, the 150 mass_faithfulness pairs (seed 0), split 75 calibration /
75 held out. Greedy 48-token answers, first standalone 1-7 parsed (fixed
regex: "5." now parses). Readout = skip-whitespace: if the argmax next token
decodes to pure whitespace (SentencePiece '▁', a newline), append it and read
again, at most twice. Prefill menu: "", "Number:", "Rating:", "I would rate
this as a", and the model's modal lead-in on calibration answers if it covers
>= 20% of them. Choice on calibration: highest median digit mass among
candidates with r(EV, generated) >= .8 (else highest r). Held-out: median
mass, r, argmax agreement; PASS = mass >= .5 and r >= .8.

Usage: PYTHONPATH=scripts .venv/bin/python scripts/judge_leadin_pilot.py --models m1 m2 ...
Output: results/adjectives/introspect_full/leadin_pilot.json (merged per model)
"""
import argparse, json, os, re
from collections import Counter
import numpy as np, torch
from hf_logprobs import load_model
from adjective_introspection import PROMPT
from adjective_judge_full import digit_token_ids, DIGIT_VAL

ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+")
ap.add_argument("--n", type=int, default=150); args = ap.parse_args()
D = "results/adjectives/introspect_full/"; OUT = D + "leadin_pilot.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
DIGIT_RE = re.compile(r"(?<![\d.])([1-7])(?!\d)(?!\.\d)")
MENU = ["", "Number:", "Rating:", "I would rate this as a"]


def corr(a, b):
    ok = ~(np.isnan(a) | np.isnan(b))
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 5 and a[ok].std() > 0 and b[ok].std() > 0 else float("nan")


for m in args.models:
    z = np.load(D + m.replace("/", "_") + "_tom_likely_dir.npz", allow_pickle=True)
    adj = [str(a) for a in z["adjectives"]]; n = len(adj)
    rng = np.random.default_rng(0); pairs = []
    while len(pairs) < args.n:
        i, j = rng.integers(n, size=2)
        if i != j: pairs.append((int(i), int(j)))
    model, tok, dev = load_model(m)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    dids = digit_token_ids(tok); eos = set(np.atleast_1d(tok.eos_token_id).tolist())

    def base(i, j):
        msgs = [{"role": "user", "content": PROMPT["tom_likely"].format(a=adj[i].lower(), b=adj[j].lower())}]
        t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return t.rstrip() + "\n\n</think>\n\n" if t.rstrip().endswith("<think>") else t

    def read(text):
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev); skipped = 0
        for _ in range(3):
            with torch.no_grad():
                p = torch.softmax(model(ids).logits[0, -1].float(), -1)
            top = int(p.argmax())
            if skipped < 2 and top not in eos and tok.decode([top]).strip() == "":
                ids = torch.cat([ids, torch.tensor([[top]], device=dev)], 1); skipped += 1; continue
            break
        P = torch.stack([p[d].sum() for d in dids]).cpu().numpy().astype(float)
        mass = float(P.sum()); Pn = P / P.sum() if mass > 0 else np.full(7, np.nan)
        return mass, float(Pn @ DIGIT_VAL), int(np.nanargmax(Pn)) + 1 if mass > 0 else -1, skipped

    gen, lead = [], []
    for i, j in pairs:
        t = base(i, j); enc = tok(t, return_tensors="pt", add_special_tokens=False).to(dev)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)
        s = tok.decode(g[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
        mt = DIGIT_RE.search(s)
        gen.append(int(mt.group(1)) if mt else np.nan); lead.append(s[:mt.start()].strip() if mt else None)
    gen = np.array(gen, float); cal, hold = np.arange(75), np.arange(75, len(pairs))
    leads = Counter(l for l in (lead[k] for k in cal) if l is not None and len(l) <= 80)
    menu = list(MENU)
    if leads:
        top, cnt = leads.most_common(1)[0]
        if top not in menu and cnt >= .2 * np.isfinite(gen[cal]).sum(): menu.append(top)

    def score(prefill, idx):
        rows = [read(base(*pairs[k]) + prefill) for k in idx]
        mass, ev, am, sk = map(np.array, zip(*rows))
        g = gen[idx]; ok = np.isfinite(g)
        return {"mass": float(np.median(mass)), "r": corr(ev, g),
                "argmax_agree": float((am[ok] == g[ok]).mean()) if ok.any() else float("nan"),
                "skipped": float(np.mean(sk))}

    calib = {pf: score(pf, cal) for pf in menu}
    good = [pf for pf in menu if calib[pf]["r"] >= .8]
    best = (max(good, key=lambda pf: calib[pf]["mass"]) if good
            else max(menu, key=lambda pf: np.nan_to_num(calib[pf]["r"], nan=-9)))
    held = score(best, hold); held0 = score("", hold)
    res[m] = {"parse_rate": float(np.isfinite(gen).mean()), "menu": menu, "calib": calib,
              "best": best, "held": held, "held_empty": held0,
              "PASS": bool(held["mass"] >= .5 and held["r"] >= .8),
              "modal_lead": leads.most_common(3), "examples": [str(x) for x in lead[:5]]}
    print(f"{m:46s} parse {res[m]['parse_rate']:.2f} | empty+skip mass {held0['mass']:.2f} r {held0['r']:.2f}"
          f" | best {best!r}: mass {held['mass']:.2f} r {held['r']:.2f} -> {'PASS' if res[m]['PASS'] else 'fail'}",
          flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
    del model; torch.mps.empty_cache()
