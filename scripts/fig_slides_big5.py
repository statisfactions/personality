"""Slide version of fig_big5_clouds (rgb 2026-11-29, reading-group deck):
per-trait human distribution vs core models on the fixed human Big5 ruler,
plus a models-vs-human table in human SD units.

Scoring duplicated from scripts/fig_big5_clouds.py (keep in sync): raw-human
varimax-5 ruler, loadings mean-partialed (Ten Berge 1999) and Loewdin-
orthonormalized; "shape" = ipsatized respondents (the slide's convention),
"raw" = human-mean-centered (amplitude left in), reported alongside.
Core = within-respondent SD >= 0.5. Caveat carried from the source: E's
loading vector is convention-dependent (congruence .67 raw vs ipsatized).

Out: ../personality-paper/figures/slides/big5_clouds.png
     ../personality-paper/_data/big5_models_vs_human.csv
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pkit

PAPER = pkit.paths.ROOT.parent / "personality-paper"
HCOL, MCOL = "#8a8a8a", "#c93a3a"

M, lab = pkit.load.load_human()
lab_l = [l.lower() for l in lab]
R = pkit.load.self_matrix(which="cohort")
M = M[:, [lab_l.index(a) for a in R.columns]]
adj = list(R.columns)
Mi, Ri = pkit.measures.ipsatize(M), pkit.measures.ipsatize(R.values)

# ---- ruler (as fig_big5_clouds.py) ----
w, v = pkit.axes.eig_axes(M, kmax=5)
L = pkit.axes.varimax(v * np.sqrt(w))
u = np.ones(len(adj)) / np.sqrt(len(adj))
Lp = L - np.outer(u, u @ L)
Uo, sv, Vt = np.linalg.svd(Lp, full_matrices=False)
Q = Uo @ Vt
MARKERS = {"E": "exciting", "A": "kind-hearted", "C": "thorough",
           "N": "troubled", "O": "intelligent"}
axmap = {}
for name, m_ in MARKERS.items():
    i = adj.index(m_); k = int(np.abs(Q[i]).argmax())
    if Q[i, k] < 0:
        Q[:, k] = -Q[:, k]
    axmap[name] = k


def scored(Zh, Zm):
    Sh, Sm = Zh @ Q, Zm @ Q
    hmu, hsd = Sh.mean(0), Sh.std(0)
    return (Sh - hmu) / hsd, (Sm - hmu) / hsd


core = R.values.std(axis=1) >= 0.50
Sh, Sm = scored(Mi, Ri); Sm = Sm[core]
Shr, Smr = scored(M - M.mean(0), R.values - M.mean(0)); Smr = Smr[core]


def poles(k, n=2):
    o = np.argsort(Q[:, k]); return [adj[i] for i in o[::-1][:n]], [adj[i] for i in o[:n]]


NAMES = {"E": "Extraversion", "A": "Agreeableness", "C": "Conscientiousness",
         "N": "Neuroticism", "O": "Openness"}
rows = []
for t, k in axmap.items():
    rows.append({"trait": t, "model_mean": Sm[:, k].mean(), "model_sd": Sm[:, k].std(),
                 "raw_model_mean": Smr[:, k].mean(), "raw_model_sd": Smr[:, k].std(),
                 "n_models": int(core.sum()), "n_humans": len(Sh)})
T = pd.DataFrame(rows).set_index("trait")
os.makedirs(PAPER / "_data", exist_ok=True)
T.round(3).to_csv(PAPER / "_data" / "big5_models_vs_human.csv")
print(T.round(2).to_markdown())

# ---- figure ----
plt.rcParams.update({"font.size": 15})
fig, axs = plt.subplots(1, 5, figsize=(16, 7), sharey=True)
rng = np.random.default_rng(0)
YL = 4.5   # a few human outliers below (counted in the footnote)
n_out = int((np.abs(Sh[:, list(axmap.values())]) > YL).any(1).sum())
for ax, (t, k) in zip(axs, axmap.items()):
    vp = ax.violinplot(Sh[:, k], positions=[0], widths=0.9, showextrema=False)
    for b in vp["bodies"]:
        b.set_facecolor(HCOL); b.set_alpha(.35); b.set_edgecolor("none")
    ax.scatter(rng.uniform(-.3, .3, len(Sh)), Sh[:, k], s=4, c=HCOL, alpha=.35, lw=0)
    ax.scatter(1 + rng.uniform(-.18, .18, len(Sm)), Sm[:, k], s=34, c=MCOL,
               alpha=.85, lw=0)
    ax.axhline(0, color="#bbbbbb", lw=1, zorder=0)
    hi, lo = poles(k)
    ax.set_title(f"{NAMES[t]}", fontsize=17, pad=8)
    ax.text(.5, .985, "+ " + ", ".join(hi), transform=ax.transAxes, ha="center",
            va="top", fontsize=11, color="#555555")
    ax.text(.5, .015, "− " + ", ".join(lo), transform=ax.transAxes, ha="center",
            va="bottom", fontsize=11, color="#555555")
    ax.set_ylim(-YL, YL)
    ax.set_xticks([0, 1], ["humans", "models"]); ax.set_xlim(-.6, 1.5)
    ax.text(1, -0.075, f"mean {T.loc[t, 'model_mean']:+.1f}\nsd {T.loc[t, 'model_sd']:.2f}",
            transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=12,
            color=MCOL)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel("score (human SDs from human mean)")
fig.suptitle(f"Self-reports on the human Big Five ruler (ipsatized): "
             f"{len(Sh)} humans vs {int(core.sum())} models", fontsize=18, y=.99)
fig.text(.01, .01, f"Axis clipped at ±{YL} human SDs ({n_out} humans have a score beyond it). "
         "Ruler: human varimax-5, mean-partialed (Ten Berge 1999); E is the least "
         "convention-stable axis.", fontsize=10, color="#777777")
fig.tight_layout(rect=(0, .04, 1, .95))
out = PAPER / "figures" / "slides" / "big5_clouds.png"
os.makedirs(out.parent, exist_ok=True)
fig.savefig(out, dpi=200)
print("wrote", out)
