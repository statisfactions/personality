"""First look at the 29-model ENACT expansion (2026-12-13), before the gate.

Per model (all 49 = 20 full-design + 29 expansion at 3x4): agreement with the
leave-one-out mean of the 20 full-design models, congruence with level-removed
HUMAN, and with HUMAN after top removal (as-is convention, residual()).
Cohort: the 20 vs 20+29 (and 20+29 minus Phi-3-medium) mean matrices against
the other channels, level and top removed, plus split-half reliability.

Out: results/persona_vectors/enact_expand_check.json
"""
import json
import numpy as np

from pkit import channels as C, load, measures

labels = load.adjectives()
mem = {c: C.members(c, labels) for c in C.CHANNELS if c != "ENACT"}
H = C.level_removed("HUMAN", "respondents", mem["HUMAN"][1])
Hr = C.residual("HUMAN", "respondents", mem["HUMAN"][1])
core = C.ENACT_ROSTER_10 + C.ENACT_WIDE
X, names = C.enact_members(labels, roster=core + C.ENACT_EXPAND)
nc = len(core)
res_of = lambda M: C._zero_diag(measures.remove_top(C.as_is(M)))
out = {"per_model": {}}
for i, m in enumerate(names):
    ref = np.delete(X[:nc], i, 0).mean(0) if i < nc else X[:nc].mean(0)
    out["per_model"][m] = {"set": "core" if i < nc else "expand", "vs_core_loo": C.congruence(X[i], ref),
                           "vs_human": C.congruence(X[i], H), "vs_human_top": C.congruence(res_of(X[i]), Hr)}
phi = names.index("microsoft_Phi-3-medium-4k-instruct")
sets = {"core20": list(range(nc)), "all49": list(range(len(names))),
        "all48_noPhi3m": [i for i in range(len(names)) if i != phi], "expand29": list(range(nc, len(names)))}
for s, idx in sets.items():
    E = X[idx].mean(0)
    memE = {**mem, "ENACT": ("matrices", X[idx], [names[i] for i in idx])}
    o = {w: C.congruence_table(w, labels, memE).loc["ENACT"].round(3).to_dict() for w in ("level", "top")}
    rng = np.random.default_rng(0); rs = []
    for _ in range(50):
        p = rng.permutation(idx); h = len(p) // 2
        rs.append(C.congruence(X[p[:h]].mean(0), X[p[h:]].mean(0)))
    o["split_half"] = float(np.mean(rs)); o["n"] = len(idx)
    out[s] = o
json.dump(out, open("results/persona_vectors/enact_expand_check.json", "w"), indent=1)
for s in sets:
    print(s, json.dumps(out[s]))
pm = out["per_model"]
for m, r in sorted(pm.items(), key=lambda kv: kv[1]["vs_core_loo"]):
    print(f"{r['set']:6s} {m:48s} loo {r['vs_core_loo']:.3f}  human {r['vs_human']:.3f}  top {r['vs_human_top']:.3f}")
