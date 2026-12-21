#!/usr/bin/env python3
"""Full 523x523 pairwise JUDGMENT matrix over the adjective set (W16 §1 follow-up).

W16's regress z-scored the eval-antonym block against the 26-word probe set — a
curated, evaluation-enriched yardstick (rgb's concern). This computes the model's
JUDGED similarity for ALL pairs of the full 523 525-PDA adjectives, so the antonym
block can be z-scored against the *full empirical distribution* of personality-
adjective pairs, and so the behavioral (write) side is available at the same
523-adjective resolution as the representation (read) side (cached acts).

Same elicitation as W15 introspection, semantic mode, valence-neutral anchor:
  "How similar in meaning are these two words, as descriptions of a person? ...
   1 = completely different in meaning, 7 = nearly the same. Number:"
read as the EV of the 1-7 digit distribution at the final token, chat-templated.

Pragmatics for the 523-word scale:
  - UPPER TRIANGLE only (i<j), mirrored — 136,503 pairs not 273,006. The W15
    directional asymmetry was a minor side-finding and the 26-word matrix was
    symmetrized anyway. (--both-directions to override.)
  - BATCHED left-padded forward passes (the single-prompt helper re-templates and
    re-encodes per call — far too slow here).
  - RESUMABLE: checkpoints the partial matrix + a progress pointer every
    --ckpt-batches batches, so a sleep/interrupt continues cleanly.

Output: results/adjectives/introspect_full/<short>.npz
  {B: (n,n) symmetrized EV, Hent: (n,n) entropy, adjectives, done, n_pairs}
plus a small <short>.json with the headline stats once complete.

Usage:
  smoke: PYTHONPATH=scripts .venv/bin/python scripts/adjective_judge_full.py \
             --models Qwen7 --limit 40
  full : PYTHONPATH=scripts .venv/bin/python scripts/adjective_judge_full.py \
             --models Qwen7 Gemma12
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from hf_logprobs import MODELS, load_model, _single_token_variants
from adjective_introspection import PROMPT, GROUPS

OUT_DIR = "results/adjectives/introspect_full"
DIGITS = ("1", "2", "3", "4", "5", "6", "7")
DIGIT_VAL = np.array([int(d) for d in DIGITS], float)


def load_adjectives():
    H = json.load(open("results/adjectives/escs_525pda_corr_raw.json"))
    return list(H["labels"])


def digit_token_ids(tok):
    """Per-digit list of single-token ids among {d, ' '+d}, with the
    SentencePiece vocab-lookup fallback (Yi encodes '1' as ['▁', '1']).
    The shared helper hf_logprobs uses."""
    out = []
    for d in DIGITS:
        ids = _single_token_variants(tok, d)
        if not ids:
            raise ValueError(f"digit {d!r} not single-token")
        out.append(ids)
    return out  # list[len 7] of list[ids]


def _last_logits(model, device, seqs, pad_id):
    """Final-position logits for token-id lists of unequal length (left-padded)."""
    L = max(len(x) for x in seqs)
    ids = torch.tensor([[pad_id] * (L - len(x)) + x for x in seqs], device=device)
    am = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in seqs], device=device)
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, -1, :].float()


def batch_ev_entropy(model, tok, device, texts, digit_ids, skip_ws=0):
    """For a batch of chat-templated prompt strings, return (ev[], entropy[],
    P[B,7], mass[]): P is the renormalized 1-7 distribution, mass the
    pre-renormalization probability on the selected digit tokens (full vocab).

    Left-padded so the final real token is at position -1 for every row. Digit
    distribution = softmax over the selected digit-token logits (variant ids
    summed per digit), renormalized within the 7 digits — matching the
    single-prompt helper's _prob_per_label.

    skip_ws (2026-11-29, judge_leadin_pilot.py): up to skip_ws times, rows
    whose argmax next token decodes to pure whitespace (SentencePiece '▁',
    a newline) get that token appended and are read again. Returns skipped[]
    as a fifth value."""
    enc = tok(texts, return_tensors="pt", add_special_tokens=False,
              padding=True).to(device)
    with torch.no_grad():
        out = model(**enc, use_cache=False)
    logits = out.logits[:, -1, :].float()             # (B, vocab); left-pad => -1 is last real
    skipped = np.zeros(len(texts), np.int8)
    if skip_ws:
        eos = set(np.atleast_1d(tok.eos_token_id).tolist())
        seqs = [ids[m.bool()].tolist() for ids, m in zip(enc.input_ids, enc.attention_mask)]
        for _ in range(skip_ws):
            top = logits.argmax(-1).tolist()
            need = [r for r, t in enumerate(top) if t not in eos and tok.decode([t]).strip() == ""]
            if not need:
                break
            for r in need:
                seqs[r] = seqs[r] + [top[r]]; skipped[r] += 1
            logits[need] = _last_logits(model, device, [seqs[r] for r in need], tok.pad_token_id)
    # gather selected logits, summing variant probs per digit
    flat_ids, owner = [], []
    for di, ids in enumerate(digit_ids):
        for tid in ids:
            flat_ids.append(tid); owner.append(di)
    sel = logits[:, torch.tensor(flat_ids, device=logits.device)]      # (B, n_sel)
    probs = torch.softmax(sel, dim=-1)                                  # renorm within selected
    mass = torch.exp(torch.logsumexp(sel, -1) - torch.logsumexp(logits, -1)).cpu().numpy()
    # sum variant columns into 7 digit buckets
    P = torch.zeros((logits.shape[0], len(DIGITS)), device=logits.device)
    owner_t = torch.tensor(owner, device=logits.device)
    P.index_add_(1, owner_t, probs)
    Pn = P.cpu().numpy()
    ev = Pn @ DIGIT_VAL
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.sum(np.where(Pn > 0, Pn * np.log(Pn), 0.0), axis=1)
    return (ev, H, Pn, mass, skipped) if skip_ws else (ev, H, Pn, mass)


def run_model(short, both_dir, batch_size, ckpt_batches, limit, mode,
              backfill=False, prefill="", skip_ws=0, tag=""):
    adjectives = load_adjectives()
    if limit:
        adjectives = adjectives[:limit]
    n = len(adjectives)
    pairs = ([(i, j) for i in range(n) for j in range(n) if i != j] if both_dir
             else [(i, j) for i in range(n) for j in range(i + 1, n)])
    os.makedirs(OUT_DIR, exist_ok=True)
    mtag = "" if mode == "semantic" else f"_{mode}"   # keep semantic runs unsuffixed
    path = f"{OUT_DIR}/{short.replace('/', '_')}{mtag}{'_dir' if both_dir else ''}{tag}{'_smoke' if limit else ''}.npz"

    B = np.full((n, n), np.nan, np.float32)
    Hent = np.full((n, n), np.nan, np.float32)
    # digit distributions (statisfactions 2026-10-18): P[i, j] = 1-7 probs,
    # Mass[i, j] = digit mass before renormalization. float16 (~4.4 MB).
    P = np.full((n, n, len(DIGITS)), np.nan, np.float16)
    Mass = np.full((n, n), np.nan, np.float16)
    Skip = np.zeros((n, n), np.int8)
    extra = lambda: ({"Skip": Skip, "prefill": np.array(prefill), "skip_ws": skip_ws}
                     if (prefill or skip_ws) else {})
    done = 0
    full_pairs = pairs
    if os.path.exists(path) and not limit:
        z = np.load(path, allow_pickle=True)
        old_adj = [str(a) for a in z["adjectives"]]
        if (old_adj == adjectives and int(z["done"]) <= len(pairs)
                and ("P" in z.files or int(z["done"]) >= len(pairs))):
            B, Hent, done = z["B"].copy(), z["Hent"].copy(), int(z["done"])
            if "P" in z.files:
                P, Mass = z["P"].copy(), z["Mass"].copy()
            if "Skip" in z.files:
                Skip = z["Skip"].copy()
            print(f"[resume] {short}: {done}/{len(pairs)} pairs done")
        elif backfill and set(old_adj) < set(adjectives):
            # 525 extension: keep every old cell, run only pairs touching
            # the new adjectives (both directions), then mark complete
            pos = {a: adjectives.index(a) for a in old_adj}
            oi = [pos[a] for a in old_adj]
            B[np.ix_(oi, oi)] = z["B"]; Hent[np.ix_(oi, oi)] = z["Hent"]
            new_idx = {i for i, a in enumerate(adjectives) if a not in pos}
            pairs = [(i, j) for (i, j) in pairs if i in new_idx or j in new_idx]
            print(f"[backfill] {short}: +{len(new_idx)} adjectives -> "
                  f"{len(pairs)} pairs")
        else:
            print(f"[restart] {short}: checkpoint mismatch, starting over")

    if done >= len(pairs):
        print(f"[skip] {short}: already complete"
              + ("" if "P" in np.load(path).files else " (no digit distributions)"))
        return path, adjectives, B, Hent

    model, tok, device = load_model(short)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    digit_ids = digit_token_ids(tok)

    # Thinking templates (Qwen3 family) default to reasoning-on; that emits
    # <think> before the answer and destroys digit-mass at the final token.
    # Force it off (templates ignore the unused variable); auto-open-think
    # templates ignore the flag, so close an empty thought (pkit.extraction).
    ct_kw = {"enable_thinking": False}

    def templ(i, j):
        msgs = [{"role": "user", "content":
                 PROMPT[mode].format(a=adjectives[i].lower(),
                                     b=adjectives[j].lower())}]
        t = tok.apply_chat_template(msgs, tokenize=False,
                                    add_generation_prompt=True, **ct_kw)
        t = t.rstrip() + "\n\n</think>\n\n" if t.rstrip().endswith("<think>") else t
        return t + prefill   # lead-in prefill (judge_leadin_pilot.py), appended as the pilot did

    t0 = time.time(); nb = 0
    for start in range(done, len(pairs), batch_size):
        chunk = pairs[start:start + batch_size]
        texts = [templ(i, j) for i, j in chunk]
        res = batch_ev_entropy(model, tok, device, texts, digit_ids, skip_ws)
        ev, H, Pb, mb = res[:4]; sk = res[4] if skip_ws else np.zeros(len(chunk), np.int8)
        for (i, j), e, h, pr, ms, k in zip(chunk, ev, H, Pb, mb, sk):
            B[i, j] = e; Hent[i, j] = h; P[i, j] = pr; Mass[i, j] = ms; Skip[i, j] = k
            if not both_dir:
                B[j, i] = e; Hent[j, i] = h; P[j, i] = pr; Mass[j, i] = ms
        done = start + len(chunk); nb += 1
        if nb % ckpt_batches == 0 or done >= len(pairs):
            np.savez(path, B=B, Hent=Hent, P=P, Mass=Mass, adjectives=np.array(adjectives),
                     done=done, n_pairs=len(pairs), **extra())
            rate = done / max(time.time() - t0, 1e-9)
            eta = (len(pairs) - done) / max(rate, 1e-9)
            print(f"  {short}: {done}/{len(pairs)} ({100*done/len(pairs):.1f}%) "
                  f"{rate:.0f} pair/s  eta {eta/60:.0f} min", flush=True)

    import gc
    del model, tok
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if pairs is not full_pairs:   # backfill: mark complete for the full list
        np.savez(path, B=B, Hent=Hent, P=P, Mass=Mass, adjectives=np.array(adjectives),
                 done=len(full_pairs), n_pairs=len(full_pairs))

    return path, adjectives, B, Hent


def headline(short, adjectives, B):
    """z-score the eval-antonym block against the FULL distribution, vs the
    26-word-set baseline — the whole point of going to full resolution."""
    idx = {w: k for k, w in enumerate(adjectives)}
    pos = [idx[w] for w in GROUPS["pos_eval"] if w in idx]
    neg = [idx[w] for w in GROUPS["neg_eval"] if w in idx]
    off = ~np.eye(len(adjectives), dtype=bool)        # all off-diagonal (both-dir safe)
    full = B[off]; full = full[~np.isnan(full)]
    m, s = np.mean(full), np.std(full)
    # both antonym directions (identical for symmetric runs, distinct for both-dir)
    ant = float(np.nanmean(np.concatenate([B[np.ix_(pos, neg)].ravel(),
                                           B[np.ix_(neg, pos)].ravel()])))
    z_full = (ant - m) / s
    # 26-word-set baseline: restrict the reference distribution to the probe set
    probe = [idx[w] for ws in GROUPS.values() for w in ws if w in idx]
    sub = B[np.ix_(probe, probe)]
    pm = ~np.eye(len(probe), dtype=bool)
    subv = sub[pm]; subv = subv[~np.isnan(subv)]
    m2, s2 = np.mean(subv), np.std(subv)
    z_probe = (ant - m2) / s2
    return {"antonym_ev": float(ant), "full_mean": float(m), "full_std": float(s),
            "antonym_z_full": float(z_full), "antonym_z_probeset": float(z_probe)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["Qwen7", "Gemma12"])
    ap.add_argument("--both-directions", action="store_true")
    ap.add_argument("--mode", default="semantic", choices=list(PROMPT),
                    help="question form (semantic | tom | tom_likely)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--ckpt-batches", type=int, default=50)
    ap.add_argument("--limit", type=int, default=None, help="first N adjectives (smoke)")
    ap.add_argument("--prefill", default="", help="assistant-turn lead-in appended after the template")
    ap.add_argument("--skip-ws", type=int, default=0, help="skip up to N whitespace argmax tokens before reading")
    ap.add_argument("--tag", default="", help="output filename suffix, e.g. _pf (keeps the original run)")
    ap.add_argument("--backfill", action="store_true",
                    help="extend existing matrices to the 525 list: run only "
                         "pairs touching adjectives the file lacks")
    args = ap.parse_args()
    for short in args.models:
        if short not in MODELS and "/" not in short:   # short name or HF repo id
            print(f"skip unknown {short}"); continue
        print(f"\n===== {short} ({MODELS.get(short, short)}) mode={args.mode} "
              f"both_dir={args.both_directions} =====")
        path, adj, B, Hent = run_model(short, args.both_directions,
                                       args.batch_size, args.ckpt_batches,
                                       args.limit, args.mode, backfill=args.backfill,
                                       prefill=args.prefill, skip_ws=args.skip_ws, tag=args.tag)
        if not args.limit:
            stats = headline(short, adj, B)
            stats["mean_entropy"] = float(np.nanmean(Hent))
            json.dump(stats, open(path.replace(".npz", ".json"), "w"), indent=2)
            print(f"  antonym EV {stats['antonym_ev']:.2f}  "
                  f"z_full {stats['antonym_z_full']:+.2f}  "
                  f"z_probeset {stats['antonym_z_probeset']:+.2f}  "
                  f"(full mean {stats['full_mean']:.2f} sd {stats['full_std']:.2f})")
    print("\ndone")


if __name__ == "__main__":
    main()
