"""Assistant-axis cosine grids, preliminary (2026-12-13). Per ENACT model
(core 10 + wide 10 + expand 29), mid layer, massive dims rescaled as in
pkit's winsorize (same column scaling applied to the axis and grand mean):
  lu   = cos(default - g, adj - g)                 (Lu et al. axis profile; = old c)
  perp = cos(default_perp, adj_perp), x_perp = x - (x.g^)g^
         = cos of axis and dir after both lose their component along g^
  half = cos(default_perp, adj - g)                (only the default orthogonalized)
g = mean of role means. Writes the profiles, the models x clusters grid,
model x model profile agreement, and correlations with desirability/SELF.
Usage: .venv/bin/python scripts/default_axis_grids.py
"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pkit
from pkit import channels as chn, facets, paths

labels = pkit.load.adjectives(); n = len(labels)
H = chn.channel_matrices(labels)["HUMAN"]; w, v = np.linalg.eigh(H); des = v[:, np.argmax(w)]
des *= np.sign(des[labels.index("kind")])
S_all, s_names = chn.self_members(labels); S_all = np.asarray(S_all, float)
ROSTER = list(chn.ENACT_ROSTER_10) + list(chn.ENACT_WIDE) + list(chn.ENACT_EXPAND)
FLAG = {"microsoft_Phi-3-medium-4k-instruct", "Qwen_Qwen2.5-0.5B-Instruct"}  # non-/weak enactors (first look)


def unit(x): return x / np.linalg.norm(x, axis=-1, keepdims=True)


def colscale(E, massive):
    """Per-column divisors that pkit.measures.winsorize applies to E."""
    keep = np.setdiff1d(np.arange(E.shape[1]), massive); std = E.std(0); cap = std[keep].max()
    f = np.ones(E.shape[1])
    for m_ in massive:
        if std[m_] > cap and cap > 0: f[m_] = std[m_] / cap
    return f


prof = {k: {} for k in ("lu", "perp", "half")}; diag = {}
for m in ROSTER:
    z = np.load(chn.enact_path(m), allow_pickle=True)
    ea = [str(a).lower() for a in z["adjectives"]]; idx = [ea.index(l) for l in labels]
    E = np.asarray(z["dir"], np.float64)[idx]; ax = np.asarray(z["axis"], np.float64); g = np.asarray(z["grand"], np.float64)
    meta = json.load(open(paths.ENACT_META / f"{m}_pda_meta.json"))
    f = colscale(E, np.asarray(meta["massive_dims"], int)); E, ax, g = E / f, ax / f, g / f
    gh = unit(g)
    ax_p = ax - (ax @ gh) * gh; E_p = E - np.outer(E @ gh, gh)
    prof["lu"][m] = unit(E) @ unit(ax)
    prof["perp"][m] = unit(E_p) @ unit(ax_p)
    prof["half"][m] = unit(E) @ unit(ax_p)
    diag[m] = dict(axis_along_g=float(unit(ax) @ gh), dir_along_g_med=float(np.median(np.abs(unit(E) @ gh))),
                   dir_along_g_r_des=float(np.corrcoef(unit(E) @ gh, des)[0, 1]),
                   axis_norm_over_dir_med=float(np.linalg.norm(ax) / np.median(np.linalg.norm(E, axis=1))))

rows = {}
for m in ROSTER:
    tail = m.split("_", 1)[-1] if "_" in m else None
    from pkit import roster as _r
    tail = _r.MODELS.get(m, m.split("_", 1)[-1]).split("/")[-1]
    ev = S_all[s_names.index(tail)] if tail in s_names else None
    r = dict(diag[m])
    for k in prof:
        p = prof[k][m]
        r[f"r_{k}_des"] = float(np.corrcoef(p, des)[0, 1])
        r[f"r_{k}_self"] = float(np.corrcoef(p[np.isfinite(ev)], ev[np.isfinite(ev)])[0, 1]) if ev is not None else np.nan
    r["r_lu_perp"] = float(np.corrcoef(prof["lu"][m], prof["perp"][m])[0, 1])
    o = np.argsort(prof["perp"][m]); r["top"] = [labels[i] for i in o[::-1][:8]]; r["bottom"] = [labels[i] for i in o[:8]]
    rows[m] = r

short = lambda m: m.split("_", 1)[-1][:22] if "_" in m else m
print(f"{'model':24s} {'ax.g':>6s} {'|d.g|':>6s} {'r(lu,perp)':>10s} {'des lu':>7s} {'des perp':>8s} {'self lu':>7s} {'self perp':>9s}")
for m, r in rows.items():
    print(f"{short(m):24s}{'*' if m in FLAG else ' '}{r['axis_along_g']:6.2f} {r['dir_along_g_med']:6.2f} {r['r_lu_perp']:10.2f} "
          f"{r['r_lu_des']:7.2f} {r['r_perp_des']:8.2f} {r['r_lu_self']:7.2f} {r['r_perp_self']:9.2f}")

good = [m for m in ROSTER if m not in FLAG]
summary = {}
for k in prof:
    M = np.array([prof[k][m] for m in good]); C = np.corrcoef(M); off = C[~np.eye(len(M), dtype=bool)]
    mean_p = M.mean(0); a, b = M[0::2].mean(0), M[1::2].mean(0)
    summary[k] = dict(pairwise_r_mean=float(off.mean()), pairwise_r_min=float(off.min()),
                      split_models_r=float(np.corrcoef(a, b)[0, 1]), mean_r_des=float(np.corrcoef(mean_p, des)[0, 1]),
                      top=[labels[i] for i in np.argsort(mean_p)[::-1][:15]], bottom=[labels[i] for i in np.argsort(mean_p)[:15]])
    print(f"\n[{k}] n={len(good)} pairwise r mean {off.mean():.2f} (min {off.min():.2f}); odd/even model halves r "
          f"{summary[k]['split_models_r']:.2f}; cohort mean vs desirability {summary[k]['mean_r_des']:.2f}")
    print("  top:", ", ".join(summary[k]["top"])); print("  bottom:", ", ".join(summary[k]["bottom"]))

# grids: models x 44 clusters (cluster-mean cosine), and model x model agreement, for perp and lu
cl = facets.clusters("blocks44", labels)
fam = lambda m: (m.split("_", 1)[-1] if "_" in m else m).lower()
order = sorted(ROSTER, key=lambda m: (fam(m).split("-")[0][:5], fam(m)))
fig, axs = plt.subplots(1, 2, figsize=(22, 13), gridspec_kw=dict(width_ratios=[1.6, 1]))
for k, axh in zip(["perp"], axs[:1]):
    G = np.array([[prof[k][m][c["idx"]].mean() for c in cl] for m in order])
    lim = np.abs(G).max()
    im = axh.imshow(G, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    axh.set_xticks(range(len(cl))); axh.set_xticklabels([c["label"] for c in cl], rotation=90, fontsize=8)
    axh.set_yticks(range(len(order))); axh.set_yticklabels([short(m) + (" *" if m in FLAG else "") for m in order], fontsize=8)
    axh.set_title("cos(default⊥, adjective⊥), ⊥ = mean direction projected out; cluster means (blocks44)")
    plt.colorbar(im, ax=axh, shrink=.5)
M = np.array([prof["perp"][m] for m in order]); C = np.corrcoef(M)
im = axs[1].imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
axs[1].set_xticks(range(len(order))); axs[1].set_xticklabels([short(m) for m in order], rotation=90, fontsize=7)
axs[1].set_yticks(range(len(order))); axs[1].set_yticklabels([short(m) for m in order], fontsize=7)
axs[1].set_title("profile agreement across models (525 adjectives)"); plt.colorbar(im, ax=axs[1], shrink=.5)
plt.tight_layout(); out = paths.ROOT / "results/persona_vectors/figs/default_axis_grids.png"; plt.savefig(out, dpi=110)
print("wrote", out)
np.savez_compressed(paths.ROOT / "results/persona_vectors/default_axis_profiles.npz", adjectives=np.array(labels), models=np.array(ROSTER),
                    **{f"{k}__{m}": prof[k][m] for k in prof for m in ROSTER})
json.dump(dict(rows=rows, summary=summary, flagged=sorted(FLAG)), open(paths.ROOT / "results/persona_vectors/default_axis_grids.json", "w"), indent=1)
