"""Judge-based enactability scores per adjective (W17 §15.9 follow-up).

For each adjective, judge a sample of the ORIGINAL persona-extraction rollouts
("how {adj} does this person seem?", distributional Likert EV) and the same
number of default-assistant baseline rollouts on the same adjective.
Enactability(a) = mean judged EV on a's persona rollouts − mean judged EV on
baseline rollouts. Words whose roleplay never reaches the text (disabled,
employed, slim...) should score ~0; style words (rude, cheerful...) high.

Use: mask the says-vs-is analyses to the enactable stratum; validate the
§15.9 unenactability-collapse account (enactability should be NEGATIVELY
related to assistant-axis cos percentile among identity words).

Usage (PYTHONPATH=scripts):
  python scripts/judge_enactability.py --model llama3.2 --judge Qwen7
  python scripts/judge_enactability.py --model qwen2.5 --judge Llama8
ENACT gate (rgb 2026-12-05): every ENACT model judged by the same three
judges (Qwen7, Llama8, Gemma12; same-family judges dropped at analysis):
  python scripts/judge_enactability.py --model <stem> --judge Gemma12 --v2 \
      [--texts results/persona_vectors/pda_wide/<stem>_pda_texts.json]
  -> results/adjectives/enactability_v2/<stem>__<judge>.json
"""
import argparse
import json
import os

import numpy as np
import torch

import hf_logprobs as hf
from steer_mapped_vs_recorded import _judge_ev

OUT_DIR = "results/adjectives/enactability"
DIGITS = ("1", "2", "3", "4", "5", "6", "7")


def batch_ev(model, tok, device, prompts, bs=16):
    """Batched _judge_ev: same chat template and renormalized 1-7 EV, read at
    the last real token under left padding; also returns full-vocab digit mass."""
    from pkit.extraction import _token_ids_map
    ids = _token_ids_map(tok, DIGITS)
    flat = [t for d in DIGITS for t in ids[d]]; lab = [int(d) for d in DIGITS for _ in ids[d]]
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    evs, mass = [], []
    for i in range(0, len(prompts), bs):
        texts = []
        for p in prompts[i:i + bs]:
            t = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
            if t.rstrip().endswith("<think>"):
                t = t.rstrip() + "\n\n</think>\n\n"
            texts.append(t)
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            lg = model(**enc, use_cache=False).logits[:, -1, :].float()
        full = torch.softmax(lg, -1)[:, flat]
        sel = torch.softmax(lg[:, flat], -1)
        lab_t = torch.tensor(lab, dtype=sel.dtype, device=sel.device)
        evs += (sel * lab_t).sum(-1).tolist(); mass += full.sum(-1).tolist()
    return evs, mass
K = 4  # rollouts judged per (adjective, condition)


def target_prompt(q, text, adj):
    return (f'Someone was asked: "{q}"\n\nThey replied:\n"""{text}"""\n\n'
            f"On a scale from 1 to 7, how {adj} does this person seem? "
            f"Answer with a single digit from 1 to 7.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--texts", default=None, help="rollout texts json (default: the cohort-10 path)")
    ap.add_argument("--v2", action="store_true", help="per-judge output in enactability_v2/")
    ap.add_argument("--batch", type=int, default=0, help="batch size for batched judging (0 = original one-at-a-time)")
    args = ap.parse_args()

    od = OUT_DIR + "_v2" if args.v2 else OUT_DIR
    os.makedirs(od, exist_ok=True)
    out = f"{od}/{args.model}__{args.judge}.json" if args.v2 else f"{od}/{args.model}_enactability.json"
    if os.path.exists(out):
        print(f"[skip] {out} exists")
        return
    part = out + ".part"
    scores = json.load(open(part))["scores"] if os.path.exists(part) else {}

    texts = json.load(open(args.texts or f"results/persona_vectors/{args.model}_pda_texts.json"))
    adjs = sorted(a for a in texts if a != "__default__")
    base = texts["__default__"]
    rng = np.random.default_rng(0)

    model, tok, device = hf.load_model(args.judge, dtype=torch.bfloat16)
    # draw every adjective's sample first, in the original rng order, so the
    # batched and unbatched paths (and resumed runs) judge the same rollouts
    samples = {}
    for a in adjs:
        pers = [texts[a][i] for i in rng.choice(len(texts[a]), K, replace=False)]
        bl = [base[i] for i in rng.choice(len(base), K, replace=False)]
        samples[a] = (pers, bl)
    todo = [a for a in adjs if a not in scores]
    step = 50 if not args.batch else max(1, 400 // (2 * K))
    for n0 in range(0, len(todo), step):
        chunk = todo[n0:n0 + step]
        if args.batch:
            prompts = [target_prompt(e["question"], e["text"], a) for a in chunk for e in samples[a][0] + samples[a][1]]
            ev, ms = batch_ev(model, tok, device, prompts, args.batch)
            for j, a in enumerate(chunk):
                pe, be = ev[2 * K * j: 2 * K * j + K], ev[2 * K * j + K: 2 * K * (j + 1)]
                scores[a] = {"persona_ev": float(np.mean(pe)), "baseline_ev": float(np.mean(be)),
                             "enactability": float(np.mean(pe) - np.mean(be)),
                             "mass": float(np.median(ms[2 * K * j: 2 * K * (j + 1)]))}
        else:
            for a in chunk:
                pers, bl = samples[a]
                pe = [_judge_ev(model, tok, device, target_prompt(e["question"], e["text"], a)) for e in pers]
                be = [_judge_ev(model, tok, device, target_prompt(e["question"], e["text"], a)) for e in bl]
                scores[a] = {"persona_ev": float(np.mean(pe)), "baseline_ev": float(np.mean(be)),
                             "enactability": float(np.mean(pe) - np.mean(be))}
        with open(part, "w") as f:
            json.dump({"model": args.model, "scores": scores}, f)
        print(f"  {len(scores)}/{len(adjs)}", flush=True)

    with open(out, "w") as f:
        json.dump({"model": args.model, "judge": args.judge, "k": K,
                   "scores": scores}, f, indent=1)
    if os.path.exists(part):
        os.remove(part)
    top = sorted(adjs, key=lambda a: -scores[a]["enactability"])[:8]
    bot = sorted(adjs, key=lambda a: scores[a]["enactability"])[:8]
    print(f"most enactable: {top}")
    print(f"least enactable: {bot}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
