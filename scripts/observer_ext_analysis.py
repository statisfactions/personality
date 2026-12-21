"""Observer extension (2026-12-13): 3 raters x every target (the 20 gate
models on their own pda rollouts, tag _pda; every other medoid-arm model).

Per target (consensus over the 3 raters, rollout-mean... see obs_matrix in
observer_pilot_grade): observer matrix vs HUMAN 44-medoid submatrix, the
diagonal gain (persona rated on its own word minus default), and how both
relate to the gate (judge-centered room gain) and to the target's own ENACT
matrix (44-medoid submatrix vs HUMAN). Rollout-source check on the 8 gate
models with both pda and medoid-arm rollouts. Pooled observer matrices.

Out: results/adjectives/observer_ext_analysis.json
"""
import glob, json, os
import numpy as np
from scipy import stats

from pkit import channels as C, load
from observer_pilot_grade import obs_matrix

OBS = "results/adjectives/observer_pilot/"
RATERS = ("Qwen7", "Llama8", "Gemma12")


def main():
    med = open("tmp/medoids44.txt").read().split()
    labs = load.adjectives(); lab = [l.lower() for l in labs]; mi = [lab.index(m) for m in med]
    Hm = np.asarray(C.human_members(labs), float)[:, mi]; Hm = Hm[~np.isnan(Hm).any(1)]
    H = C._zero_diag(np.corrcoef((Hm - Hm.mean(1, keepdims=True)).T))
    targets = sorted({os.path.basename(p)[:-4].rsplit("__", 1)[0] for p in glob.glob(f"{OBS}*.npz")})
    targets = [t for t in targets if all(os.path.exists(f"{OBS}{t}__{r}.npz") for r in RATERS)]
    gate = json.load(open("results/adjectives/enact_gate_grade.json"))["models"]
    enact_stems = set(C.ENACT_ROSTER_10 + C.ENACT_WIDE + C.ENACT_EXPAND)
    out = {"per_target": {}}
    allEV = []
    for t in targets:
        Z = {r: np.load(f"{OBS}{t}__{r}.npz") for r in RATERS}
        ps = list(Z["Qwen7"]["personas"]); di = ps.index("__default__")
        cons = np.mean([Z[r]["EV"] for r in RATERS], 0); allEV.append(cons)
        M = obs_matrix(cons)
        gain = float(np.mean([np.nanmean(cons[ps.index(m), :, j]) - np.nanmean(cons[di, :, j]) for j, m in enumerate(med)]))
        stem = t[:-4] if t.endswith("_pda") else t
        row = {"source": "pda" if t.endswith("_pda") else "medoids", "human": C.congruence(M, H), "diag_gain": gain,
               "gate_room_centered": gate.get(stem, {}).get("oof_room_centered")}
        if stem in enact_stems:
            X, _ = C.enact_members(labs, roster=(stem,))
            row["enact44_human"] = C.congruence(X[0][np.ix_(mi, mi)], H)
            row["obs_vs_enact44"] = C.congruence(M, X[0][np.ix_(mi, mi)])
        out["per_target"][t] = row
    pt = out["per_target"]
    # rollout-source check
    pairs = [t[:-4] for t in pt if t.endswith("_pda") and t[:-4] in pt]
    src = {}
    for s in pairs:
        A = obs_matrix(np.mean([np.load(f"{OBS}{s}_pda__{r}.npz")["EV"] for r in RATERS], 0))
        B = obs_matrix(np.mean([np.load(f"{OBS}{s}__{r}.npz")["EV"] for r in RATERS], 0))
        src[s] = {"r_pda_vs_medoids": C.congruence(A, B), "gain_pda": pt[s + "_pda"]["diag_gain"], "gain_medoids": pt[s]["diag_gain"]}
    out["source_check"] = src
    # one entry per model (prefer pda for gate models)
    uniq = {}
    for t, r in pt.items():
        s = t[:-4] if t.endswith("_pda") else t
        if s not in uniq or r["source"] == "pda":
            uniq[s] = r
    g = [(r["diag_gain"], r["gate_room_centered"]) for r in uniq.values() if r["gate_room_centered"] is not None]
    e = [(r["human"], r["enact44_human"]) for r in uniq.values() if "enact44_human" in r]
    gh = [(r["diag_gain"], r["human"]) for r in uniq.values()]
    out["summary"] = {
        "n_models": len(uniq),
        "obs_human_median": float(np.median([r["human"] for r in uniq.values()])),
        "obs_human_range": [float(min(r["human"] for r in uniq.values())), float(max(r["human"] for r in uniq.values()))],
        "spearman_gain_vs_gate": [float(stats.spearmanr(*zip(*g))[0]), len(g)],
        "spearman_obshuman_vs_enacthuman": [float(stats.spearmanr(*zip(*e))[0]), len(e)],
        "spearman_gain_vs_obshuman": float(stats.spearmanr(*zip(*gh))[0]),
        "pooled_human": C.congruence(obs_matrix(np.concatenate(allEV)), H)}
    json.dump(out, open("results/adjectives/observer_ext_analysis.json", "w"), indent=1)
    print(json.dumps(out["summary"], indent=1)); print(json.dumps(src, indent=1))
    for s, r in sorted(uniq.items(), key=lambda kv: kv[1]["diag_gain"]):
        print(f"{s:46s} {r['source']:7s} gain {r['diag_gain']:+.2f}  obs~H {r['human']:.3f}  "
              f"gate {r['gate_room_centered'] if r['gate_room_centered'] is None else round(r['gate_room_centered'], 2)}  "
              f"enact44~H {r.get('enact44_human', float('nan')):.3f}  obs~enact {r.get('obs_vs_enact44', float('nan')):.3f}")


if __name__ == "__main__":
    main()
