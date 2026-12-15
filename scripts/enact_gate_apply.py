"""Apply the ENACT gate to the 29-model expansion (2026-12-14). Rule fixed
2026-12-06: judge-centered out-of-family room gain >= 1.0, with judge offsets
frozen from the 20 (enact_gate_grade.json). Scores the 20 the same way for
reference; E5 checks the gate against ENACT-vs-core r (enact_expand_check.json).

Out: results/adjectives/enact_gate_apply.json
"""
import json
import numpy as np
from scipy.stats import spearmanr
from enact_gate_grade import JUDGES, family, load, stats
from pkit.channels import ENACT_ROSTER_10, ENACT_WIDE, ENACT_EXPAND

THRESH = 1.0
g = json.load(open("results/adjectives/enact_gate_grade.json"))
off = g["judge_room_offsets"]   # judge mean minus grand mean, over the 20
chk = json.load(open("results/persona_vectors/enact_expand_check.json"))["per_model"]

out = {}
for m in list(ENACT_ROSTER_10) + list(ENACT_WIDE) + list(ENACT_EXPAND):
    row = {J: stats(load(m, J)) for J in JUDGES}
    oof = [J for J, f in JUDGES.items() if f != family(m)]
    c = float(np.mean([row[J]["room"] - off[J] for J in oof]))
    out[m] = dict(set="expand" if m in ENACT_EXPAND else "core20", centered_room=c, passes=c >= THRESH,
                  per_judge_room={J: row[J]["room"] for J in JUDGES}, n_room={J: row[J]["n_room"] for J in JUDGES},
                  vs_core=chk.get(m, {}).get("vs_core_loo"))
    old = g["models"].get(m, {}).get("oof_room_centered")
    if old is not None:
        assert abs(old - c) < 1e-9, (m, old, c)   # same statistic as the grade

exp = {m: r for m, r in out.items() if r["set"] == "expand"}
print(f"{'model':44s} {'set':6s} {'room':>6s}  {'vs core':>7s}  pass")
for m, r in sorted(out.items(), key=lambda kv: kv[1]["centered_room"]):
    vc = f"{r['vs_core']:.2f}" if r["vs_core"] is not None else "  -"
    print(f"{m:44s} {r['set']:6s} {r['centered_room']:6.2f}  {vc:>7s}  {'yes' if r['passes'] else 'NO'}")
fails = [m for m, r in exp.items() if not r["passes"]]
passing = sorted((r["centered_room"], m) for m, r in exp.items() if r["passes"])
x = [r["centered_room"] for r in exp.values()]; y = [r["vs_core"] for r in exp.values()]
rho = spearmanr(x, y).statistic
rho_nophi = spearmanr(*zip(*[(r["centered_room"], r["vs_core"]) for m, r in exp.items() if "Phi-3-medium" not in m])).statistic
print(f"\nexpand fails: {fails}")
print("bottom five passing:", [m for _, m in passing[:5]])
print(f"E5 Spearman(gate, vs core) over 29: {rho:.2f}; without Phi-3-medium {rho_nophi:.2f}")
core_min = min(r["centered_room"] for r in out.values() if r["set"] == "core20")
print(f"core20 minimum {core_min:.2f}; expand passing below that: "
      f"{[m for c, m in passing if c < core_min]}")
json.dump(dict(threshold=THRESH, offsets=off, models=out, expand_fails=fails, spearman_gate_vs_core=rho,
               spearman_no_phi3m=rho_nophi), open("results/adjectives/enact_gate_apply.json", "w"), indent=1)
