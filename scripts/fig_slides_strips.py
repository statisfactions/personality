"""Slide strips for overview_slides.qmd (rgb 2026-11-29): the level-removed
cluster grids of fig_cluster_grids_paper.py (blocks44, shared +-0.6 scale),
one panel per channel, with the channels not yet introduced faded out, so the
deck can build up panel by panel.

Part 1 (models' view of human personality): Human | Represent | Judge | Enact
  strip_p1_{all,human,represent,judge}.png  (all = every panel active)
Part 2 (model personalities): Human | Self | Default Enact
  strip_p2_{all,self}.png. Default Enact: each model's assistant-axis
  profile, cos(default_perp, adjective_perp) over the 525 (mean direction
  projected out; scripts/default_axis_grids.py), treated like SELF: models
  as respondents, rows centered, correlated across models (2026-12-13; was
  a placeholder). Phi-3-medium and Qwen2.5-0.5B excluded (non-/weak enactors).

Usage: .venv/bin/python scripts/fig_slides_strips.py [--out ../personality-paper/figures/slides]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pkit import channels as chn, facets, load

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "personality-paper" / "figures" / "slides"))
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)

labels = load.adjectives()
mem = {c: chn.members(c, labels) for c in chn.CHANNELS}
LV = chn.channel_level_removed(labels, mem)
G = {c: chn.blockify(m) for c, m in LV.items()}
cl = facets.clusters("blocks44")
breaks = np.cumsum([sum(1 for c in cl if c["branch"] == b) for b in sorted({c["branch"] for c in cl})])[:-1]
edges = [0] + list(breaks) + [44]
band = [max(cl[lo:hi], key=lambda c: len(c["members"]))["label"] for lo, hi in zip(edges[:-1], edges[1:])]
N = {c: (None if mem[c][2] is None else len(mem[c][2])) for c in chn.CHANNELS}
_z = np.load(Path(__file__).resolve().parents[1] / "results/persona_vectors/default_axis_profiles.npz")
_FLAG = {"microsoft_Phi-3-medium-4k-instruct", "Qwen_Qwen2.5-0.5B-Instruct"}
assert list(_z["adjectives"]) == list(labels)
_X = np.array([_z[f"perp__{m}"] for m in _z["models"] if m not in _FLAG])
LV["DEFAULT"] = chn.level_removed("SELF", "respondents", _X)  # row-center, correlate across models
G["DEFAULT"] = chn.blockify(LV["DEFAULT"]); N["DEFAULT"] = len(_X)
V = 0.6


def strip(panels, active, fname):
    """panels: channel names, or ("placeholder", title, text)."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.6))
    for i, (ax, p) in enumerate(zip(axes, panels)):
        on = (p if isinstance(p, str) else p[1]) in active
        if isinstance(p, tuple):
            ax.set_facecolor("#f2f2f2"); ax.text(.5, .5, p[2], ha="center", va="center", fontsize=11,
                                                 color="#333" if on else "#bbb", transform=ax.transAxes, wrap=True)
            title = p[1]
        else:
            ax.imshow(G[p], cmap="RdBu_r", vmin=-V, vmax=V, alpha=1.0 if on else 0.12)
            for b in breaks:
                ax.axhline(b - .5, color="k", lw=.4, alpha=.5 if on else .1)
                ax.axvline(b - .5, color="k", lw=.4, alpha=.5 if on else .1)
            title = "Default Enact" if p == "DEFAULT" else p.title()
            if p != "HUMAN" and on:
                ax.set_xlabel(f"r = {chn.congruence(LV[p], LV['HUMAN']):.2f} with Human", fontsize=11)
            if i == 0:
                for bi, nm in enumerate(band):
                    ax.text(-1.2, (edges[bi] + edges[bi + 1] - 1) / 2, nm, fontsize=9, ha="right", va="center",
                            alpha=1 if on else .2)
            if N[p] and on:
                title += f" (n = {N[p]})"
        ax.set_title(title, fontsize=14, color="k" if on else "#bbb")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_alpha(1 if on else .15)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("wrote", OUT / fname)


P1 = ["HUMAN", "REPRESENT", "JUDGE", "ENACT"]
strip(P1, set(P1), "strip_p1_all.png")
strip(P1, {"HUMAN"}, "strip_p1_human.png")
strip(P1, {"HUMAN", "REPRESENT"}, "strip_p1_represent.png")
strip(P1, {"HUMAN", "REPRESENT", "JUDGE"}, "strip_p1_judge.png")
P2 = ["HUMAN", "SELF", "DEFAULT"]
strip(P2, {"HUMAN", "SELF", "DEFAULT"}, "strip_p2_all.png")
strip(P2, {"HUMAN", "SELF"}, "strip_p2_self.png")
print(f"Default Enact vs SELF r = {chn.congruence(LV['DEFAULT'], LV['SELF']):.2f}")
for c in chn.CHANNELS:
    print(f"n {c}: {N[c] if N[c] else mem[c][1].shape[0]}")
