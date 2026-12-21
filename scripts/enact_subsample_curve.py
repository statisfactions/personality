"""How many ENACT prompts does a persona matrix need? (rgb 2026-12-05)

The full recipe is 5 system framings x 12 questions = 60 rollouts per
adjective (~31k generations per model). From the saved per-rollout
mid-layer acts (no GPU), rebuild each model's ENACT matrix from a subset
of the design, n_sys framings x n_q questions, and compare it with the
full-design matrix. Matrix (523 adjectives: the two
backfilled ones are left out) = cosine of massive-dim-winsorized persona
vectors (pkit.channels.enact_members convention), vectors = persona mean
minus grand mean over the SAME rows.

Per model, design and draw:
  r_full   off-diagonal r(subset matrix, full matrix) -- overlapping rows,
           so optimistic for the larger designs
  r_disj   r between two DISJOINT subsets of the same design (where two
           fit), the honest reliability of a run at that size
  human    congruence of the subset matrix with level-removed HUMAN
Cohort: the same, on the mean matrix over all models (what the paper uses),
per draw with the same design.

Prediction registered before running (2026-12-05): 2 framings x 6
questions (12 of 60 rollouts) gives r_full >= .95 for most models.

Usage: PYTHONPATH=scripts .venv/bin/python scripts/enact_subsample_curve.py
           [--models ...] [--draws 6]
Out:   results/persona_vectors/enact_subsample_curve.json
"""
import argparse, glob, json, os
import numpy as np
import torch

from extract_persona_vectors import QUESTIONS
from pkit import channels as C, load, measures

PV = "results/persona_vectors"
DESIGNS = [(1, 2), (1, 4), (1, 12), (2, 3), (2, 6), (3, 4), (2, 12), (5, 3), (3, 12), (5, 6), (5, 12)]


def model_files():
    out = {}
    for p in sorted(glob.glob(f"{PV}/enact_mid/*.npz")):
        m = os.path.basename(p)[:-4]
        out[m] = (f"{PV}/{m}_pda.pt", None, f"{PV}/{m}_pda_texts.json")
    for p in sorted(glob.glob(f"{PV}/pda_wide/*_pda.pt")):
        m = os.path.basename(p)[:-7]
        out[m] = (p, f"{PV}/pda_wide/{m}_pda_acts.pt", f"{PV}/pda_wide/{m}_pda_texts.json")
    return out


def load_acts(pt, acts_pt, labels):
    b = torch.load(pt, map_location="cpu", weights_only=False, mmap=True)
    mid = b["report"]["mid_layer"]; massive = np.asarray(b["report"]["massive_dims"], int)
    acts = b["acts"] if acts_pt is None else torch.load(acts_pt, map_location="cpu", weights_only=False, mmap=True)
    if isinstance(acts, dict) and "acts" in acts and not isinstance(acts["acts"], torch.Tensor):
        acts = acts["acts"]
    li = list(b["acts_layers"]).index(mid)
    keys = {k.lower(): k for k in acts}
    A = np.stack([np.asarray(acts[keys[l]])[:, li, :].astype(np.float64) for l in labels])
    return A, massive                                       # (525, 60, H)


def design_index(texts_path, labels):
    texts = json.load(open(texts_path))
    keys = {k.lower(): k for k in texts}
    t0 = texts[keys[labels[0]]]
    q_of = np.array([QUESTIONS.index(r["question"]) for r in t0])
    sys_ids = {s: i for i, s in enumerate(dict.fromkeys(r["sys"] for r in t0))}
    s_of = np.array([sys_ids[r["sys"]] for r in t0])
    return q_of, s_of


def matrix(A, rows, massive):
    M = A[:, rows].mean(1)
    V = M - M.mean(0)
    return C._zero_diag(measures.cos_sim(measures.winsorize(V, massive)))


def offr(X, Y):
    m = ~np.eye(len(X), dtype=bool)
    return float(np.corrcoef(X[m], Y[m])[0, 1])


def draw_rows(rng, q_of, s_of, n_s, n_q, avoid=None):
    """Rows of a random n_s x n_q sub-design; if avoid is given, disjoint from it
    in both framings and questions when possible (else None)."""
    S, Q = np.unique(s_of), np.unique(q_of)
    if avoid is not None:
        S = np.setdiff1d(S, avoid[0]) if len(S) - len(avoid[0]) >= n_s else S
        Q = np.setdiff1d(Q, avoid[1])
        if len(Q) < n_q:
            return None
    ss = rng.choice(S, n_s, replace=False); qq = rng.choice(Q, n_q, replace=False)
    return np.where(np.isin(s_of, ss) & np.isin(q_of, qq))[0], (ss, qq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--draws", type=int, default=6)
    args = ap.parse_args()
    # the cohort-10's 525-backfill adjectives live in a separate run with its
    # own design; leave them out so every model has the same 60-row design
    labels = [l for l in load.adjectives() if l not in ("insensitive", "inspirational")]
    H = C.level_removed("HUMAN", "respondents", C.human_members(labels))
    files = model_files()
    models = args.models or list(files)
    res = {"designs": DESIGNS, "models": {}}
    cohort_full, cohort_sub = [], {d: [[] for _ in range(args.draws)] for d in DESIGNS}
    for m in models:
        pt, apt, tp = files[m]
        A, massive = load_acts(pt, apt, labels)
        q_of, s_of = design_index(tp, labels)
        assert A.shape[1] == len(q_of) == 60, (m, A.shape)
        full = matrix(A, np.arange(60), massive); cohort_full.append(full)
        out = {"human_full": C.congruence(full, H)}
        for d in DESIGNS:
            n_s, n_q = d; rf, rd, hu = [], [], []
            for k in range(args.draws):
                rng = np.random.default_rng(1000 * k + 10 * n_s + n_q)
                rows, used = draw_rows(rng, q_of, s_of, n_s, n_q)
                X = matrix(A, rows, massive); cohort_sub[d][k].append(X)
                rf.append(offr(X, full)); hu.append(C.congruence(X, H))
                other = draw_rows(rng, q_of, s_of, n_s, n_q, avoid=used)
                if other is not None:
                    rd.append(offr(X, matrix(A, other[0], massive)))
            out[f"{n_s}x{n_q}"] = {"r_full": float(np.mean(rf)), "r_disj": float(np.mean(rd)) if rd else None,
                                   "human": float(np.mean(hu))}
        res["models"][m] = out
        print(m, f"human_full {out['human_full']:.3f}",
              " ".join(f"{k}:{v['r_full']:.3f}/{(v['r_disj'] or float('nan')):.3f}" for k, v in out.items() if k != "human_full"),
              flush=True)
        del A
    Cf = np.mean(cohort_full, 0)
    res["cohort"] = {"human_full": C.congruence(Cf, H)}
    for d in DESIGNS:
        Xs = [np.mean(x, 0) for x in cohort_sub[d]]
        res["cohort"][f"{d[0]}x{d[1]}"] = {"r_full": float(np.mean([offr(X, Cf) for X in Xs])),
                                          "human": float(np.mean([C.congruence(X, H) for X in Xs]))}
    print("COHORT", json.dumps(res["cohort"], indent=1))
    json.dump(res, open(f"{PV}/enact_subsample_curve.json", "w"), indent=1)


if __name__ == "__main__":
    main()
