"""Grade the observer-report pilot (O1-O4; rgb 2026-12-06).

Respondents = rollouts (45 personas x 2 per target). Observer matrix =
correlation across rollouts of row-centered 44-word rated profiles (the
HUMAN/SELF "rows" level removal), compared with HUMAN's medoid submatrix
(respondents row-centered over the same 44 words).

O1  per-rater pooled matrix vs HUMAN at .55-.80; >= .70 pooled over raters.
O2  matrices sharing a rater agree more than matrices sharing a target.
O3  villain personas rated at the floor (EV < 2) on virtue words.
O4  no same-family rating bias (diagonal gain, rater x target family).

Out: results/adjectives/observer_pilot_grade.json
"""
import glob, itertools, json, os
import numpy as np

from pkit import channels as C, load, measures

OBS = "results/adjectives/observer_pilot/"
RATERS = {"Qwen7": "qwen", "Llama8": "llama", "Gemma12": "gemma"}
FAM = {"Qwen": "qwen", "gemma": "gemma", "istral": "mistral"}
VILLAIN = ["mean", "arrogant", "bossy", "crabby", "inconsiderate", "unfriendly", "aggressive", "annoying"]
MORAL = ["trustworthy", "kind-hearted", "polite", "open-minded", "respected"]
COMPETENT = ["organized", "competent", "professional"]


def fam(t):
    return next(f for k, f in FAM.items() if k in t)


def obs_matrix(EV):
    X = EV.reshape(-1, EV.shape[-1])
    X = X[~np.isnan(X).any(1)]
    X = X - X.mean(1, keepdims=True)
    return C._zero_diag(np.corrcoef(X.T))


def main():
    med = open("tmp/medoids44.txt").read().split()
    Hraw = C.human_members(load.adjectives())
    lab = [l.lower() for l in load.adjectives()]
    Hm = np.asarray(Hraw, float)[:, [lab.index(m) for m in med]]
    Hm = Hm[~np.isnan(Hm).any(1)]
    H = C._zero_diag(np.corrcoef((Hm - Hm.mean(1, keepdims=True)).T))
    Hres = C._zero_diag(measures.remove_pc1(H))
    runs = {}
    for p in sorted(glob.glob(f"{OBS}*.npz")):
        t, r = os.path.basename(p)[:-4].split("__")
        z = np.load(p); runs[(t, r)] = z
    targets = sorted({t for t, _ in runs})
    out = {"n_human": int(len(Hm)), "per_run": {}, "per_rater": {}}
    mats = {}
    for (t, r), z in runs.items():
        M = obs_matrix(z["EV"]); mats[(t, r)] = M
        out["per_run"][f"{t}__{r}"] = {"human": C.congruence(M, H), "human_res": C.congruence(C._zero_diag(measures.remove_pc1(M)), Hres),
                                       "mass": float(np.nanmedian(z["Mass"]))}
    allEV = []
    for r in RATERS:
        EV = np.concatenate([runs[(t, r)]["EV"] for t in targets]); allEV.append(EV)
        M = obs_matrix(EV)
        out["per_rater"][r] = {"human": C.congruence(M, H), "human_res": C.congruence(C._zero_diag(measures.remove_pc1(M)), Hres)}
    Mall = obs_matrix(np.concatenate(allEV))
    out["pooled"] = {"human": C.congruence(Mall, H), "human_res": C.congruence(C._zero_diag(measures.remove_pc1(Mall)), Hres)}
    # mean of per-rater profiles (rollout x word averaged over raters) -- the "consensus observer"
    cons = np.mean([np.concatenate([runs[(t, r)]["EV"] for t in targets]) for r in RATERS], 0)
    Mc = obs_matrix(cons)
    out["consensus"] = {"human": C.congruence(Mc, H), "human_res": C.congruence(C._zero_diag(measures.remove_pc1(Mc)), Hres)}
    # O2
    same_r, same_t, same_f = [], [], []
    for a, b in itertools.combinations(mats, 2):
        c = C.congruence(mats[a], mats[b])
        if a[1] == b[1]:
            (same_f if fam(a[0]) == fam(b[0]) else same_r).append(c)
        elif a[0] == b[0]:
            same_t.append(c)
    out["O2"] = {"share_rater_diff_family": float(np.mean(same_r)), "share_rater_same_family": float(np.mean(same_f)),
                 "share_target": float(np.mean(same_t))}
    # O3: villain personas on virtue words (persona means over rollouts and targets, per rater)
    pers = list(runs[(targets[0], "Qwen7")]["personas"])
    o3 = {}
    for r in RATERS:
        EV = np.concatenate([runs[(t, r)]["EV"] for t in targets])            # (9*45, R, 44) stacked by target
        EV = EV.reshape(len(targets), len(pers), -1, len(med))
        vi = [pers.index(v) for v in VILLAIN]; di = pers.index("__default__")
        for name, words in (("moral", MORAL), ("competent", COMPETENT)):
            wi = [med.index(w) for w in words]
            cells = EV[:, vi][..., wi]
            o3[f"{r}_{name}"] = {"mean_ev": float(np.nanmean(cells)), "share_lt2": float(np.nanmean(cells < 2)),
                                 "default_ev": float(np.nanmean(EV[:, di][..., wi]))}
    out["O3"] = o3
    # O4: diagonal gain = EV(persona p rated on p) - EV(default rated on p)
    gain = {}
    for (t, r), z in runs.items():
        EV = z["EV"]; ps = list(z["personas"]); di = ps.index("__default__")
        g = [np.nanmean(EV[ps.index(m), :, j]) - np.nanmean(EV[di, :, j]) for j, m in enumerate(med)]
        gain[(t, r)] = float(np.mean(g))
    G = np.array([[gain[(t, r)] for r in RATERS] for t in targets])
    resid = G - G.mean(1, keepdims=True) - G.mean(0, keepdims=True) + G.mean()
    same = np.array([[fam(t) == f for f in RATERS.values()] for t in targets])
    out["O4"] = {"gain_table": {t: dict(zip(RATERS, map(float, G[i]))) for i, t in enumerate(targets)},
                 "same_family_resid_mean": float(resid[same].mean()), "other_resid_mean": float(resid[~same].mean()),
                 "resid_sd": float(resid.std())}
    json.dump(out, open("results/adjectives/observer_pilot_grade.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_run"}, indent=1))
    for k, v in out["per_run"].items():
        print(f"{k:55s} human {v['human']:.3f} res {v['human_res']:.3f} mass {v['mass']:.2f}")


if __name__ == "__main__":
    main()
