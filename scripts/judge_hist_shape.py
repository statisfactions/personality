"""JUDGE EV-histogram shape per model, grouped by family (rgb 2026-12-05:
"the histograms are pretty different but do tend to family"). Per included
model (prefill rerun where it exists): int = share of EVs within .1 of an
integer (clumpy = committed single-digit answers), Sarle bimodality
coefficient, smoothed mode count, and the 1-7 histogram; then eta^2 of
family for each shape feature (families with >= 3 models).
Usage: .venv/bin/python scripts/judge_hist_shape.py
"""
import numpy as np, glob, os, re
from scipy import stats
from pkit import channels as C, load, paths
labels = load.adjectives(); off = ~np.eye(525, dtype=bool)
EXCL = {"CohereLabs_aya-expanse-32b","deepseek-ai_DeepSeek-R1-Distill-Llama-8B","google_gemma-2b-it","internlm_internlm2_5-7b-chat",
        "internlm_internlm3-8b-instruct","mistralai_Mistral-Small-24B-Instruct-2501","stabilityai_stablelm-2-12b-chat","tiiuae_falcon-7b-instruct"}
ROSTER_FAM = {"Aya":"cohere","FalconMamba":"falcon","Gemma":"gemma","Gemma12":"gemma","Gemma27":"gemma","Gemma4":"gemma",
              "Llama":"llama","Llama8":"llama","Phi4":"phi","Qwen":"qwen","Qwen32":"qwen","Qwen7":"qwen"}
def fam(s):
    if s in ROSTER_FAM: return ROSTER_FAM[s]
    s2 = s.lower()
    for k, f in [("r1-distill","deepseek-r1"),("llama","llama"),("vicuna","llama"),("qwen","qwen"),("gemma","gemma"),("phi","phi"),
                 ("mistral","mistral"),("ministral","mistral"),("zephyr","mistral"),("olmo","olmo"),("falcon","falcon"),("yi-","yi"),
                 ("granite","granite"),("glm","glm"),("smollm","smollm"),("exaone","exaone"),("c4ai","cohere"),("nemotron","llama")]:
        if k in s2: return f
    return "?"
rows = []
for p in sorted(glob.glob(f"{paths.INTROSPECT}/*_tom_likely_dir.npz")):
    s = os.path.basename(p).split("_tom_likely")[0]
    if s in EXCL: continue
    pf = p.replace(".npz", "_pf.npz"); src = pf if os.path.exists(pf) else p
    B = C.judge_B(src, labels); x = B[off]; x = x[np.isfinite(x)]
    near = np.mean(np.abs(x - np.round(x)) < .1)          # EVs at an integer = committed answers
    g = stats.skew(x); k = stats.kurtosis(x)
    bc = (g**2 + 1) / (k + 3)                              # Sarle; > .555 suggests bimodal
    h, _ = np.histogram(x, bins=np.linspace(1, 7, 31)); hs = np.convolve(h, [1,2,1], "same")
    modes = sum(1 for i in range(1, 29) if hs[i] > hs[i-1] and hs[i] >= hs[i+1] and hs[i] > .15 * hs.max())
    rows.append((fam(s), s[:34], near, bc, modes, np.round(np.histogram(x, bins=np.arange(.5, 8))[0] / len(x), 2)))
rows.sort()
for f, s, n, b, m, h in rows: print(f"{f:12s} {s:34s} int {n:.2f}  BC {b:.2f}  modes {m}  {' '.join(f'{v:.2f}' for v in h)}")
import pandas as pd
df = pd.DataFrame([(r[0], r[2], r[3], r[4]) for r in rows], columns=["fam","int","bc","modes"])
print(df.groupby("fam").agg(n=("int","size"), int=("int","mean"), bc=("bc","mean"), modes=("modes","mean")).round(2))
# family signal: one-way ANOVA-ish eta^2 for each feature, families with n>=3
d3 = df[df.fam.map(df.fam.value_counts()) >= 3]
for c in ["int","bc"]:
    tot = ((d3[c]-d3[c].mean())**2).sum(); w = d3.groupby("fam")[c].apply(lambda v: ((v-v.mean())**2).sum()).sum()
    print(c, "eta2 (fam n>=3)", round(1 - w/tot, 2), "n", len(d3))
