"""Is the Gemma12 judge's enactability bump smooth or concentrated? (rgb 2026-12-06)

D[m, a] = Gemma12 enactability - mean(Qwen7, Llama8), over the 20 gate
models and 525 adjectives. Splits the bump into persona-EV and default-EV
parts, measures how much is per-adjective vs per-model vs a constant, and
relates the per-adjective bump to desirability (HUMAN mean rating, the
assistant-shape proxy) and to the other judges' default EV (room).
Prediction (chat, before running): concentrated on undesirable adjectives,
carried by persona EV, not default EV.

Out: results/adjectives/gemma_judge_bump.json
"""
import glob, json, os
import numpy as np
from scipy import stats

from pkit import channels as C, load

G = "results/adjectives/enactability_v2/"


def main():
    models = sorted({os.path.basename(p).split("__")[0] for p in glob.glob(f"{G}*__Qwen7.json")} - {"microsoft_Phi-3-medium-4k-instruct_medoids"}
                    - {p for p in os.listdir(G) if "_medoids" in p})
    models = [m for m in models if "_medoids" not in m]
    adjs = sorted(json.load(open(f"{G}{models[0]}__Qwen7.json"))["scores"])
    def arr(J, f):
        return np.array([[json.load(open(f"{G}{m}__{J}.json"))["scores"][a][f] for a in adjs] for m in models])
    P = {J: arr(J, "persona_ev") for J in ("Qwen7", "Llama8", "Gemma12")}
    B = {J: arr(J, "baseline_ev") for J in ("Qwen7", "Llama8", "Gemma12")}
    E = {J: P[J] - B[J] for J in P}
    other = lambda X: (X["Qwen7"] + X["Llama8"]) / 2
    D = E["Gemma12"] - other(E); DP = P["Gemma12"] - other(P); DB = B["Gemma12"] - other(B)
    # two-way decomposition of D
    gm = D.mean(); am = D.mean(0) - gm; mm = D.mean(1) - gm; res = D - gm - am[None] - mm[:, None]
    ss = lambda x: float((x ** 2).sum())
    tot = ss(D)
    dec = {"constant": D.size * gm ** 2 / tot, "adjective": ss(np.broadcast_to(am, D.shape)) / tot,
           "model": ss(np.broadcast_to(mm[:, None], D.shape)) / tot, "residual": ss(res) / tot}
    # desirability: HUMAN mean self-rating per adjective
    lab = [l.lower() for l in load.adjectives()]
    Hm = np.nanmean(np.asarray(C.human_members(load.adjectives()), float), 0)
    des = np.array([Hm[lab.index(a.lower())] for a in adjs])
    room = other(B).mean(0)
    ad = D.mean(0)
    q = np.quantile(ad, [.1, .25, .5, .75, .9])
    srt = np.argsort(ad)
    top = np.sort(ad)[::-1]; share_top10 = float(top[: len(top) // 10].sum() / ad.sum())
    out = {"mean_bump": float(gm), "persona_part": float(DP.mean()), "default_part": float(-DB.mean()),
           "decomposition_share": dec, "adj_bump_quantiles": dict(zip(["p10", "p25", "p50", "p75", "p90"], map(float, q))),
           "share_of_bump_in_top10pct_adjs": share_top10, "share_adjs_bump_lt0": float((ad < 0).mean()),
           "spearman_bump_desirability": float(stats.spearmanr(ad, des)[0]),
           "spearman_bump_otherjudge_default": float(stats.spearmanr(ad, room)[0]),
           "spearman_persona_part_desirability": float(stats.spearmanr(DP.mean(0), des)[0]),
           "spearman_default_part_desirability": float(stats.spearmanr(-DB.mean(0), des)[0]),
           "adj_bump_split_half_models": float(np.corrcoef(D[::2].mean(0), D[1::2].mean(0))[0, 1]),
           "top": [(adjs[i], round(float(ad[i]), 2), round(float(DP.mean(0)[i]), 2), round(float(-DB.mean(0)[i]), 2)) for i in srt[::-1][:20]],
           "bottom": [(adjs[i], round(float(ad[i]), 2), round(float(DP.mean(0)[i]), 2), round(float(-DB.mean(0)[i]), 2)) for i in srt[:12]],
           "per_model": {m: round(float(gm + mm[i]), 2) for i, m in enumerate(models)}}
    # bump by desirability quintile, split into parts
    qs = np.quantile(des, [0, .2, .4, .6, .8, 1])
    out["by_desirability_quintile"] = []
    for k in range(5):
        sel = (des >= qs[k]) & (des <= qs[k + 1]) if k == 4 else (des >= qs[k]) & (des < qs[k + 1])
        out["by_desirability_quintile"].append({"q": k + 1, "des_range": [round(float(qs[k]), 2), round(float(qs[k + 1]), 2)],
                                               "bump": round(float(ad[sel].mean()), 2), "persona_part": round(float(DP.mean(0)[sel].mean()), 2),
                                               "default_part": round(float(-DB.mean(0)[sel].mean()), 2),
                                               "others_default_ev": round(float(room[sel].mean()), 2)})
    json.dump(out, open("results/adjectives/gemma_judge_bump.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
