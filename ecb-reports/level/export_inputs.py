"""Export the inputs for the SELF level analyses (R / Rmd) via the canonical pkit loaders.

Writes to ecb-reports/level/_cache/ (gitignored: this repo is public, the data are not):
  self_long.csv   paper SELF roster (channels.self_members), model x framing x adjective:
                  EV, entropy, and the 1-7 distribution p1..p7
  human_wide.csv  HUMAN respondents x 525 raw ratings (pkit.load.load_human: label-swap
                  repair applied; NaNs left as NaN, NOT column-mean imputed)
  sdy.csv         Hampson (1987) British desirability norms (263 of the 525)
and roster_self.csv (model, repo, developer, base, family) next to this script (no data in it).

Run from the analysis repo root:
  PERSONALITY_DATA=../personality-paper/data python3 ecb-reports/level/export_inputs.py
(an empty PERSONALITY_DATA reads live results/ instead of the paper snapshot).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from pkit import channels, load, paths  # noqa: E402

CACHE = HERE / "_cache"
CACHE.mkdir(exist_ok=True)

# developer = HF org that did the post-training; base = whose pretrained weights.
ORG_TO_DEV = {"01-ai": "Yi", "CohereLabs": "Cohere", "HuggingFaceH4": "HuggingFace",
              "LGAI-EXAONE": "LG", "Qwen": "Qwen", "THUDM": "Zhipu", "allenai": "AllenAI",
              "google": "Google", "ibm-granite": "IBM", "meta-llama": "Meta",
              "microsoft": "Microsoft", "mistralai": "Mistral", "tiiuae": "TII"}
BASE_OVERRIDE = {"Llama-3.1-Tulu-3-8B": "Meta", "zephyr-7b-beta": "Mistral"}


# family = base lineage: whose pretrained model line (Tulu -> Llama, zephyr -> Mistral)
def family(model, dev):
    m = model.lower()
    for key, fam in [("tulu", "Llama"), ("zephyr", "Mistral"), ("aya", "Aya"),
                     ("command-r", "Command R"), ("falcon-mamba", "Falcon-Mamba"),
                     ("falcon3", "Falcon3"), ("olmo", "OLMo")]:
        if key in m:
            return fam
    return {"Yi": "Yi", "LG": "EXAONE", "Qwen": "Qwen", "Zhipu": "GLM", "Google": "Gemma",
            "IBM": "Granite", "Meta": "Llama", "Microsoft": "Phi", "Mistral": "Mistral"}[dev]

labels = load.adjectives()
_, names = channels.self_members(labels=labels)
by_repo = load.self_paths("cohort")

rows, roster = [], []
for repo, p in sorted(by_repo.items()):
    model = repo.split("/")[-1]
    if model not in names:
        continue
    dev = ORG_TO_DEV[repo.split("/")[0]]
    roster.append({"model": model, "repo": repo, "developer": dev,
                   "base": BASE_OVERRIDE.get(model, dev),
                   "family": family(model, dev), "file": os.path.basename(p)})
    res = json.load(open(p))["results"]
    for f, block in res.items():
        for a in labels:
            r = block[a]
            rows.append((model, f, a, r["ev"], r.get("entropy"),
                         *[r["dist"][str(k)] for k in range(1, 8)]))
assert len(roster) == len(names) == 49, len(roster)

pd.DataFrame(roster).to_csv(HERE / "roster_self.csv", index=False)
pd.DataFrame(rows, columns=["model", "framing", "adjective", "ev", "entropy",
                           *[f"p{k}" for k in range(1, 8)]]).to_csv(
    CACHE / "self_long.csv", index=False)

# HUMAN without the imputation load_human applies: redo its steps, keep NaN.
import pyreadstat  # noqa: E402
df, meta = pyreadstat.read_por(str(paths.HUMAN_POR))
deny = {c for c in df.columns if (meta.column_names_to_labels.get(c) or c) in load.DENY_LABELS}
cols = [c for c in df.columns if c.upper() != "ID" and c not in deny]
A = df[cols].astype(float)
lab = {c: (meta.column_names_to_labels.get(c) or c) for c in cols}
for x, y in load.SWAPPED_LABEL_PAIRS:
    cx = [c for c in cols if lab[c] == x]
    cy = [c for c in cols if lab[c] == y]
    if cx and cy:
        A[[cx[0], cy[0]]] = A[[cy[0], cx[0]]].values
A.columns = [lab[c].lower() for c in cols]
A = A[labels]
# sanity: matches load_human after its imputation
M, hl = load.load_human()
hl = [l.lower() for l in hl]
M = M[:, [hl.index(l) for l in labels]]
assert np.allclose(np.where(np.isnan(A.values), M, A.values), M)
A.to_csv(CACHE / "human_wide.csv", index=False)

pd.read_csv(paths.HAMPSON_SDY).assign(adjective=lambda d: d.adjective.str.lower()).to_csv(
    CACHE / "sdy.csv", index=False)

print(f"SELF {len(roster)} models, {len(rows)} rows; HUMAN {A.shape}, "
      f"{int(A.isna().sum().sum())} missing; data from {paths.SELF_DIR}")
