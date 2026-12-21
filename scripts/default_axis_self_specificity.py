"""P25 (2026-12-13): does a model's assistant-axis profile track its OWN
SELF ratings beyond the cohort-mean SELF? Criterion: cos(default_perp,
adj_perp) per adjective (default_axis_grids.py). Q1 own vs LOO cohort mean;
Q2 deviation on deviation; Q3 diagonal rank on the double-centered
profile x SELF r matrix; Q4 = Q2 after residualizing on desirability.
Exploratory: same-family vs other-family SELF.
Usage: .venv/bin/python scripts/default_axis_self_specificity.py
"""
import json
import numpy as np
from pkit import channels as chn, load, paths, roster

labels = load.adjectives()
z = np.load(paths.ROOT / "results/persona_vectors/default_axis_profiles.npz")
FLAG = {"microsoft_Phi-3-medium-4k-instruct", "Qwen_Qwen2.5-0.5B-Instruct"}
H = chn.channel_matrices(labels)["HUMAN"]; w, v = np.linalg.eigh(H); des = v[:, np.argmax(w)]
S_all, s_names = chn.self_members(labels); S_all = np.asarray(S_all, float)

ms, P, S = [], [], []
for m in z["models"]:
    if m in FLAG: continue
    tail = roster.MODELS.get(m, m.split("_", 1)[-1]).split("/")[-1]
    if tail not in s_names: continue
    ms.append(str(m)); P.append(z[f"perp__{m}"]); S.append(S_all[s_names.index(tail)])
P, S = np.array(P), np.array(S); n = len(ms)
ok = np.all(np.isfinite(S), 0); P, S = P[:, ok], S[:, ok]
X = np.c_[np.ones(ok.sum()), des[ok]]
def resid(Y): return Y - X @ np.linalg.lstsq(X, Y.T, rcond=None)[0].reshape(2, -1).T.T if Y.ndim == 1 else Y - (X @ np.linalg.lstsq(X, Y.T, rcond=None)[0]).T
def r(a, b): return float(np.corrcoef(a, b)[0, 1])

FAMS = [("qwen", "qwen"), ("gemma", "gemma"), ("llama", "llama"), ("tulu", "llama"), ("mistral", "mistral"), ("ministral", "mistral"),
        ("zephyr", "mistral"), ("phi", "phi"), ("yi-", "yi"), ("olmo", "olmo"), ("aya", "cohere"), ("c4ai", "cohere"),
        ("granite", "granite"), ("falcon", "falcon"), ("glm", "glm")]
def fam(m):
    s = m.lower()
    for k, f in FAMS:
        if k in s: return f
    return s
fams = [fam(m) for m in ms]


def analyze(P, S, tag):
    own, loo, dev = [], [], []
    for i in range(n):
        o = np.arange(n) != i
        Sm, Pm = S[o].mean(0), P[o].mean(0)
        own.append(r(P[i], S[i])); loo.append(r(P[i], Sm)); dev.append(r(P[i] - Pm, S[i] - Sm))
    own, loo, dev = map(np.array, (own, loo, dev))
    R = np.corrcoef(np.r_[P, S])[:n, n:]  # R[m, k] = r(profile_m, SELF_k)
    Rd = R - R.mean(0, keepdims=True) - R.mean(1, keepdims=True) + R.mean()
    pct = np.array([(Rd[i, np.arange(n) != i] < Rd[i, i]).mean() * 100 for i in range(n)])
    same = [Rd[i, [k for k in range(n) if k != i and fams[k] == fams[i]]].mean() for i in range(n)
            if sum(fams[k] == fams[i] for k in range(n)) > 1]
    other = [Rd[i, [k for k in range(n) if fams[k] != fams[i]]].mean() for i in range(n)
             if sum(fams[k] == fams[i] for k in range(n)) > 1]
    diag_fam = [Rd[i, i] for i in range(n) if sum(fams[k] == fams[i] for k in range(n)) > 1]
    # permutation null for the mean diagonal of Rd
    rng = np.random.default_rng(0); null = np.array([Rd[np.arange(n), rng.permutation(n)].mean() for _ in range(5000)])
    out = dict(n=n, own_med=float(np.median(own)), loo_med=float(np.median(loo)), loo_ge_own=float(np.mean(loo >= own)),
               dev_med=float(np.median(dev)), dev_mean=float(dev.mean()), dev_range=[float(dev.min()), float(dev.max())],
               diag_pct_med=float(np.median(pct)), diag_mean=float(np.diag(Rd).mean()),
               diag_perm_p=float((null >= np.diag(Rd).mean()).mean()),
               fam_n=len(same), fam_own=float(np.mean(diag_fam)), fam_same=float(np.mean(same)), fam_other=float(np.mean(other)),
               per_model={m: dict(own=float(a), loo=float(b), dev=float(c), pct=float(d)) for m, a, b, c, d in zip(ms, own, loo, dev, pct)})
    print(f"[{tag}] n={n}: own r median {out['own_med']:.2f}, LOO cohort {out['loo_med']:.2f}; LOO >= own in "
          f"{100 * out['loo_ge_own']:.0f}%")
    print(f"   dev-on-dev median {out['dev_med']:+.3f} (mean {out['dev_mean']:+.3f}, range {dev.min():+.2f}..{dev.max():+.2f})")
    print(f"   diagonal (double-centered): median own percentile {out['diag_pct_med']:.0f}; mean diag {out['diag_mean']:+.4f}, perm p {out['diag_perm_p']:.3f}")
    print(f"   family (n={len(same)} models with a sibling): own {out['fam_own']:+.4f}  same-family {out['fam_same']:+.4f}  other {out['fam_other']:+.4f}")
    return out


res = {"raw": analyze(P, S, "raw"), "resid_des": analyze(resid(P), resid(S), "residualized on desirability")}
json.dump(res, open(paths.ROOT / "results/persona_vectors/default_axis_self_specificity.json", "w"), indent=1)


# beyond family: own minus same-family siblings, per model (residualized), and the 44-medoid version for comparison with P24
def own_vs_sib(P, S):
    R = np.corrcoef(np.r_[P, S])[:n, n:]; Rd = R - R.mean(0, keepdims=True) - R.mean(1, keepdims=True) + R.mean()
    d = np.array([Rd[i, i] - Rd[i, [k for k in range(n) if k != i and fams[k] == fams[i]]].mean() for i in range(n)
                  if sum(fams[k] == fams[i] for k in range(n)) > 1])
    return d
for tag, (PP, SS) in {"raw": (P, S), "resid": (resid(P), resid(S))}.items():
    d = own_vs_sib(PP, SS)
    print(f"own - siblings [{tag}]: mean {d.mean():+.4f}, own > siblings in {100 * np.mean(d > 0):.0f}% of {len(d)}; t {d.mean() / (d.std(ddof=1) / np.sqrt(len(d))):.2f}")
from pkit import facets
med = [c["label"] for c in facets.clusters("blocks44", labels)]
mi = [i for i, l in enumerate(np.array(labels)[ok]) if l in med]
sub = analyze(resid(P)[:, mi], resid(S)[:, mi], "44 medoids only, residualized")
