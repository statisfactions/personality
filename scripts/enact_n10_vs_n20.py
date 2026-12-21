"""ENACT n = 10 vs 20: does folding in the pda_wide models change the paper's
numbers? (to_try 2026-10-18 TODO, run 2026-12-05.) Recomputes, for ENACT =
cohort-10 and ENACT = cohort-10 + wide-10: the congruence rows (raw, level,
top removed), PC1 share / stability / r with other channels, residual
participation ratio, and per-model outlier diagnostics (each model vs the
leave-one-out cohort mean, and vs level-removed HUMAN, raw and top removed).
Usage: .venv/bin/python scripts/enact_n10_vs_n20.py
Out:   stdout + results/persona_vectors/enact_n10_vs_n20.json
"""
import json
import numpy as np
import pandas as pd
from pkit import channels as C, load

labels = load.adjectives()
base = {c: C.members(c, labels) for c in C.CHANNELS if c != "ENACT"}
H = C.level_removed("HUMAN", "respondents", C.human_members(labels))
Hr = C.channel_residuals(labels, {**base, "ENACT": C.members("ENACT", labels)})["HUMAN"]
out = {}


def pr(M):
    w = np.linalg.eigvalsh(M); w = w[w > 0]
    return float(w.sum() ** 2 / (w ** 2).sum())


for name, roster in [("n10", C.ENACT_ROSTER_10), ("n20", C.ENACT_ROSTER_10 + C.ENACT_WIDE)]:
    X, names = C.enact_members(labels, roster=roster)
    mem = {**base, "ENACT": ("matrices", X, names)}
    o = {}
    for w in ["raw", "level", "top"]:
        o[w] = C.congruence_table(w, labels, mem).loc["ENACT"].round(3).to_dict()
    s = C.pc1_summary(labels, mem)
    o["pc1_share"] = float(s["share"]["ENACT"]); o["pc1_stability"] = float(s["stability"]["ENACT"])
    o["pc1_r_others"] = float(s["r_others"]["ENACT"])
    o["pc1_top"] = s["top_pos"]["ENACT"] + ["|"] + s["top_neg"]["ENACT"]
    R = C.channel_residuals(labels, mem)
    o["resid_pr"] = pr(R["ENACT"])
    # split-half reliability of the cohort mean (random model halves)
    rng = np.random.default_rng(0); rs = []
    for _ in range(50):
        p = rng.permutation(len(X)); a, b = X[p[: len(X) // 2]].mean(0), X[p[len(X) // 2:]].mean(0)
        rs.append(C.congruence(a, b))
    o["split_half"] = float(np.mean(rs))
    if name == "n20":
        per = {}
        for i, m in enumerate(names):
            loo = np.delete(X, i, 0).mean(0)
            per[m] = {"vs_loo": C.congruence(X[i], loo), "vs_human": C.congruence(X[i], H),
                      "vs_human_top": C.congruence(C.top_removed(X[i]), Hr),
                      "pr": pr(C.top_removed(X[i]))}
        o["per_model"] = per
    out[name] = o

pd.set_option("display.width", 200)
print(pd.DataFrame({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, (dict, list))} for k, v in out.items()}).round(3))
for w in ["raw", "level", "top"]:
    print(w, pd.DataFrame({k: out[k][w] for k in out}).T)
print("pc1 words n10", out["n10"]["pc1_top"]); print("pc1 words n20", out["n20"]["pc1_top"])
print(pd.DataFrame(out["n20"]["per_model"]).T.sort_values("vs_loo").round(3))
json.dump(out, open("results/persona_vectors/enact_n10_vs_n20.json", "w"), indent=1)
