"""Grade the MT-Bench register test (M1-M3; rgb 2026-12-06).

Per model (llama3.2, qwen2.5, gemma3): the ENACT matrix from MT-Bench first
turns (3 framings x 12 questions, pda_register/) vs the advice-question
matrix from the same 3 framings x 12 advice questions (cohort run's saved
acts). Same 523 labels, same mid layer, winsorized cosine of persona mean
minus grand mean (enact_subsample_curve.matrix).

M1  r(MT-Bench, advice) >= .85 per model.
M2  MT-Bench residual PR (top component removed) >= 1.2 x advice.
M3  human congruence (level-removed HUMAN) within +-.05 of advice.
Reliability context: question split-halves (6 vs 6) within each register,
and the cross-register r disattenuated by them.

Out: results/persona_vectors/register_mtbench_grade.json
"""
import json
import numpy as np
import torch

from enact_subsample_curve import load_acts, matrix, offr
from pkit import channels as C, load

PV = "results/persona_vectors"


def pr(M):
    """Participation ratio of the positive part of the ZERO-diagonal spectrum
    (what the M2 grade used; not a variance share, see pr_unit)."""
    w = np.linalg.eigvalsh(M); w = w[w > 0]
    return float(w.sum() ** 2 / (w ** 2).sum())


def pr_unit(M):
    """Participation ratio with the unit diagonal restored (eigenvalues + 1),
    the spectrum_share(diag="ones") convention; counts the noise floor."""
    w = np.linalg.eigvalsh(M) + 1.0
    return float(w.sum() ** 2 / (w ** 2).sum())


def rows_for(texts_path, labels, templates, questions=None):
    t = json.load(open(texts_path)); keys = {k.lower(): k for k in t}
    t0 = t[keys[labels[0]]]
    fr = [templates.index(next(s for s in templates if s.format(adj=keys[labels[0]]) == r["sys"])) for r in t0]
    qs = sorted(dict.fromkeys(r["question"] for r in t0), key=[r["question"] for r in t0].index)
    q = [qs.index(r["question"]) for r in t0]
    return np.array(fr), np.array(q)


def main():
    labels = [l for l in load.adjectives() if l not in ("insensitive", "inspirational")]
    H = C.level_removed("HUMAN", "respondents", C.human_members(labels))
    out = {}
    for m in ["llama3.2", "qwen2.5", "gemma3"]:
        res = {}
        mats = {}
        for reg, pt, apt, tp in [("advice", f"{PV}/{m}_pda.pt", None, f"{PV}/{m}_pda_texts.json"),
                                 ("mtbench", f"{PV}/pda_register/{m}_mtbench.pt", f"{PV}/pda_register/{m}_mtbench_acts.pt",
                                  f"{PV}/pda_register/{m}_mtbench_texts.json")]:
            tmpl = torch.load(pt, map_location="cpu", weights_only=False, mmap=True)["sys_templates"]
            A, massive = load_acts(pt, apt, labels)
            fr, q = rows_for(tp, labels, tmpl)
            keep = np.where(fr < 3)[0]
            full = matrix(A, keep, massive)
            h1 = matrix(A, keep[q[keep] % 2 == 0], massive); h2 = matrix(A, keep[q[keep] % 2 == 1], massive)
            sb = 2 * offr(h1, h2) / (1 + offr(h1, h2))
            mats[reg] = full
            res[reg] = {"rows": int(len(keep)), "pr_top_removed": pr(C.top_removed(full)),
                        "pr_top_removed_unitdiag": pr_unit(C.top_removed(full)), "human": C.congruence(full, H),
                        "human_top": C.congruence(C.top_removed(full), C.top_removed(H)),
                        "split_half_q": offr(h1, h2), "spearman_brown": sb}
            del A
        r = offr(mats["advice"], mats["mtbench"])
        res["r_cross"] = r
        res["r_cross_disatt"] = r / np.sqrt(res["advice"]["spearman_brown"] * res["mtbench"]["spearman_brown"])
        res["pr_ratio"] = res["mtbench"]["pr_top_removed"] / res["advice"]["pr_top_removed"]
        res["human_diff"] = res["mtbench"]["human"] - res["advice"]["human"]
        out[m] = res
        print(m, json.dumps(res, indent=1), flush=True)
    json.dump(out, open(f"{PV}/register_mtbench_grade.json", "w"), indent=1)


if __name__ == "__main__":
    main()
