"""The five channels as 525-adjective similarity matrices, built from the
current artifacts with the adopted cooking (2026-09-17 centralization).

Every channel comes in two forms: the per-respondent / per-model MEMBERS
(what split-half reliability is computed over) and the COHORT matrix
(zero-diagonal, raw correlation-like units in [-1, 1]):

    HUMAN      700 ESCS respondents x 525 ratings      -> Pearson item matrix
    SELF       core instruct models x 525 framing-mean EVs (within-model
               SD >= 0.5)                               -> Pearson item matrix
    REPRESENT  per-model column-centered cosine of mid-layer activations,
               massive dims winsorized (cached in represent_model_grids.npz
               key `cos`), core models only            -> mean matrix
    JUDGE      per-model tom_likely EV matrix -> pairs-only potential ->
               level pinned to medP=.5 -> implied phi, CLIPPED to [-1, 1]
                                                        -> mean matrix
    ENACT      per-model persona-vector cosine, meta massive dims winsorized
                                                        -> mean matrix

Level removed (the summary figures' first row since 2026-10-10) and top
removal (the second row; recipe adopted 2026-09-22, to_try.md
"RECIPE ADOPTED"): remove level where it lives (LEVEL below: HUMAN/SELF
row-center the respondent x item design matrix and re-correlate; REPRESENT/
ENACT nothing, their column-centered cosines are already centered; JUDGE
double-center phi), then remove the largest eigencomponent. The former
grand-mean version survives only as top_removed(), a LEGACY comparison.
"""
import glob
import json
import os

import numpy as np

from . import cooking, facets, load, measures, paths, roster

CHANNELS = ["HUMAN", "SELF", "REPRESENT", "JUDGE", "ENACT"]
CORE_SD = 0.50
PHI_CLIP = 1.0
REPRESENT_CACHE = str(paths.REPRESENT_GRIDS)  # root-relative (callable from ../personality-paper)


def _zero_diag(S):
    S = np.array(S, float)
    np.fill_diagonal(S, 0.0)
    return S


def center(M):
    """Grand-mean centering: subtract the off-diagonal mean (units kept)."""
    B = np.array(M, float)
    m = ~np.eye(len(B), dtype=bool)
    B[m] -= B[m].mean()
    return B


def top_removed(M):
    """LEGACY (pre-2026-09-22): grand-mean centering, then remove the largest
    eigencomponent. Superseded by residual()/channel_residuals(); kept for
    the comparison rows and for reproducing earlier numbers."""
    return measures.remove_pc1(center(M))


def double_center(S):
    """Gower double centering J S J (J = I - 11'/n), zero diagonal."""
    S = np.asarray(S, float); n = len(S)
    Jm = np.eye(n) - np.ones((n, n)) / n
    return _zero_diag(Jm @ S @ Jm)


# Adopted level-removal recipe (rgb, 2026-09-22): remove each channel's
# LEVEL where it lives. HUMAN/SELF: row-center the respondent x item design
# matrix (center-only ipsatization), then correlate items -- so the grid and
# the factor analysis are one object. REPRESENT/ENACT: nothing -- column-
# centered cosines are already centered (matrix centering is inert, r .999).
# JUDGE: double-center phi, which carries a level and is not a correlation
# matrix. The residual then removes the largest eigencomponent (desirability).
LEVEL = {"HUMAN": "rows", "SELF": "rows", "REPRESENT": "none", "ENACT": "none", "JUDGE": "double"}


def _unit_diag(S):
    S = np.array(S, float)
    np.fill_diagonal(S, 1.0)
    return S


def level_removed(channel, kind, X, keep_diag=False):
    """Cohort 525 matrix with the channel's level removed (see LEVEL).
    keep_diag=False (default): zero diagonal, for off-diagonal (Mantel)
    comparison. keep_diag=True: the similarity matrix AS IS, for anything
    spectral (rgb 2026-12-08): unit diagonal for correlations and cosines;
    for JUDGE, phi with its unit diagonal, then Gower-centered without
    re-zeroing (J S J keeps its own, non-constant diagonal)."""
    how = LEVEL[channel]
    if how == "rows":
        assert kind == "respondents"
        X = np.asarray(X, float)
        S = cohort_matrix(kind, X - X.mean(1, keepdims=True))
    else:
        S = cohort_matrix(kind, X)
    if not keep_diag:
        return double_center(S) if how == "double" else S
    S = _unit_diag(S)
    if how == "double":
        n = len(S); Jm = np.eye(n) - np.ones((n, n)) / n
        return Jm @ S @ Jm
    return S


def residual(channel, kind, X, keep_diag=False):
    """Level removed, then the top eigencomponent of the as-is matrix
    (diagonal included) removed. Zero diagonal unless keep_diag.
    (Before 2026-12-08: the top component of the zero-diagonal matrix,
    residual_legacy; same eigenvector for unit-diagonal channels, but it
    under-removed by v_i v_j off the diagonal, and for JUDGE the vector
    itself differed.)"""
    R = measures.remove_top(level_removed(channel, kind, X, keep_diag=True))
    return R if keep_diag else _zero_diag(R)


def residual_legacy(channel, kind, X):
    """Pre-2026-12-08 residual: top component of the zero-diagonal matrix."""
    return _zero_diag(measures.remove_pc1(level_removed(channel, kind, X)))


def channel_level_removed(labels=None, mem=None, keep_diag=False):
    """Dict of the five level-removed cohort matrices (the summary figures'
    first row, rgb 2026-10-10; the raw native coefficients stay available
    from channel_matrices for the SELF section's messiness). keep_diag: as is,
    for spectral work (see level_removed)."""
    labels = labels or load.adjectives()
    mem = mem or {c: members(c, labels) for c in CHANNELS}
    return {c: level_removed(c, mem[c][0], mem[c][1], keep_diag) for c in CHANNELS}


def channel_residuals(labels=None, mem=None, keep_diag=False):
    """Dict of the five residual matrices (adopted recipe)."""
    labels = labels or load.adjectives()
    mem = mem or {c: members(c, labels) for c in CHANNELS}
    return {c: residual(c, mem[c][0], mem[c][1], keep_diag) for c in CHANNELS}


def as_is(M):
    """A matrix for spectral work: unchanged if it carries a diagonal; a
    zero-diagonal correlation/cosine matrix gets its unit diagonal back.
    (Exact for every channel except a zero-diagonal level-removed JUDGE,
    whose Gower diagonal is not constant: pass level_removed(...,
    keep_diag=True) for that.)"""
    M = np.array(M, float)
    return _unit_diag(M) if np.allclose(np.diag(M), 0) else M


# ---- members ---------------------------------------------------------------

def human_members(labels=None):
    """Respondents x 525 raw ratings, aligned to the canonical label order."""
    labels = labels or load.adjectives()
    Hm, hlab = load.load_human()
    hlab = [l.lower() for l in hlab]
    return Hm[:, [hlab.index(l) for l in labels]]


def self_members(labels=None, core_sd=CORE_SD):
    """Core instruct models x 525 framing-mean EVs; returns (X, names)."""
    R = load.self_matrix(which="cohort", labels=labels)
    keep = R.values.std(1) >= core_sd
    return R.values[keep], list(R.index[keep])


def represent_members(labels=None, core_sd=CORE_SD):
    """Per-model raw cosine matrices for the core models; returns (grids, names).
    Core = the SELF core roster (self_members), matched on the repo tail.
    (2026-10-10 fix: the former per-model SELF-file lookup by repo id failed
    for the deep-cohort models stored under short names, and a bare except
    dropped 10 core models silently — REPRESENT was n=40, should be 50.)"""
    labels = labels or load.adjectives()
    z = np.load(REPRESENT_CACHE, allow_pickle=True)
    names = [str(x) for x in z["names"]]
    core = set(self_members(labels, core_sd)[1])
    keep = [i for i, n in enumerate(names) if n.split("_", 1)[-1] in core]
    return z["cos"][keep].astype(np.float32), [names[i] for i in keep]


# The JUDGE roster is explicit (2026-10-18): the wide-roster JUDGE chain writes
# into the same directory, with partial checkpoints under the final filename,
# so a glob would pull new (and half-filled) models into the paper's channel
# mid-run. Adding models is a deliberate step.
JUDGE_ROSTER_12 = ("Aya", "FalconMamba", "Gemma", "Gemma12", "Gemma27", "Gemma4",
                   "Llama", "Llama8", "Phi4", "Qwen", "Qwen32", "Qwen7")
# Inclusion rule (rgb 2026-12-05; paper_notes Judge): median digit mass at the
# read position >= .5, in the original run or the prefill rerun (_pf, used
# when it exists). 57 in (56 after the 2026-12-15 dedupe below); excluded: R1-Distill-Llama-8B, stablelm-2-12b,
# Mistral-Small-24B, aya-expanse-32b, gemma-2b-it, InternLM2.5/3, falcon-7b.
# 2026-12-15: meta-llama_Llama-3.1-8B-Instruct removed: same model as Llama8 in
# the 12 (two runs, r .95), so the roster double-counted it. 56 models.
JUDGE_PREFILL = (
    "HuggingFaceH4_zephyr-7b-beta", "Qwen_Qwen2.5-14B-Instruct", "Qwen_Qwen3-8B",
    "THUDM_glm-4-9b-chat-hf", "allenai_OLMo-2-1124-13B-Instruct",
    "deepseek-ai_DeepSeek-R1-Distill-Qwen-7B", "google_gemma-2-2b-it", "google_gemma-7b-it",
    "lmsys_vicuna-7b-v1.5", "meta-llama_Llama-2-13b-chat-hf", "meta-llama_Llama-2-7b-chat-hf",
    "meta-llama_Llama-3.2-1B-Instruct",
    "meta-llama_Meta-Llama-3-8B-Instruct", "microsoft_Phi-3-medium-4k-instruct",
    "microsoft_Phi-3-mini-4k-instruct", "microsoft_Phi-3.5-mini-instruct", "microsoft_phi-4",
    "mistralai_Mistral-7B-Instruct-v0.1", "mistralai_Mistral-7B-Instruct-v0.3")
JUDGE_WIDE = (
    "01-ai_Yi-1.5-34B-Chat", "01-ai_Yi-1.5-6B-Chat", "01-ai_Yi-1.5-9B-Chat",
    "CohereLabs_c4ai-command-r7b-12-2024", "HuggingFaceTB_SmolLM2-1.7B-Instruct",
    "LGAI-EXAONE_EXAONE-3.5-7.8B-Instruct", "Qwen_Qwen1.5-7B-Chat", "Qwen_Qwen2-7B-Instruct",
    "Qwen_Qwen2.5-0.5B-Instruct", "Qwen_Qwen2.5-1.5B-Instruct", "Qwen_Qwen3-14B",
    "Qwen_Qwen3.8-27B", "allenai_Llama-3.1-Tulu-3-8B", "allenai_OLMo-2-0325-32B-Instruct",
    "google_gemma-2-27b-it", "google_gemma-2-9b-it", "google_gemma-3-1b-it",
    "ibm-granite_granite-3.1-8b-instruct", "ibm-granite_granite-3.3-8b-instruct",
    "mistralai_Ministral-8B-Instruct-2410", "mistralai_Mistral-Nemo-Instruct-2407",
    "nvidia_Llama-3.1-Nemotron-Nano-8B-v1", "tiiuae_Falcon3-10B-Instruct",
    "tiiuae_Falcon3-3B-Instruct", "tiiuae_Falcon3-7B-Instruct")
JUDGE_ROSTER = JUDGE_ROSTER_12 + JUDGE_PREFILL + JUDGE_WIDE


def judge_path(stem):
    """A roster model's tom_likely file: the prefill rerun if it exists."""
    pf = paths.INTROSPECT / f"{stem}_tom_likely_dir_pf.npz"
    return pf if pf.exists() else paths.INTROSPECT / f"{stem}_tom_likely_dir.npz"


def judge_members(labels=None, phi_clip=PHI_CLIP, roster=JUDGE_ROSTER):
    """Per-model clipped implied-phi matrices (adopted cooking); returns (mats, names).
    roster: model stems (default: the 56 under the inclusion rule; JUDGE_ROSTER_12
    for the pre-2026-12-05 channel)."""
    labels = labels or load.adjectives()
    mats, names = [], []
    for stem in roster:
        B = judge_B(judge_path(stem), labels)
        if B is None:                                  # checkpoint of a running model
            continue
        mats.append(judge_phi(B, phi_clip))
        names.append(stem)
    return np.array(mats), names


def judge_phi(B, phi_clip=PHI_CLIP):
    """One model's tom_likely EV matrix -> clipped implied phi (adopted cooking:
    pairs-only potential, level pinned to medP = .5, EV/8 map), zero diagonal."""
    psi = cooking.pairs_potential(B)
    P = np.clip(np.exp(psi - np.median(psi) + np.log(0.5)), 0.01, 0.99)
    return _zero_diag(np.clip(cooking.implied_phi(cooking.EV2P(B), P), -phi_clip, phi_clip))


def judge_B(path, labels=None):
    """EV matrix B (row = premise "very a", col = target b) from a
    *_tom_likely_dir*.npz, in label order; None if the run is incomplete."""
    labels = labels or load.adjectives()
    z = np.load(path, allow_pickle=True)
    if "n_pairs" in z.files and int(z["done"]) < int(z["n_pairs"]):
        return None
    ja = [str(a).lower() for a in z["adjectives"]]
    if not set(labels) <= set(ja):
        return None
    idx = [ja.index(l) for l in labels]
    return np.asarray(z["B"], float)[np.ix_(idx, idx)]


# ---- JUDGE floor ("never") response style (rgb 2026-11-30) ------------------
# Some models answer "1 = very unlikely" for a whole band of merely-unlikely
# pairs (zephyr, gemma-2-2b, Phi-3.5, Qwen1.5, granite: 13-26% of cells at
# EV < 1.25, vs 0-2% for most). FLOOR_EV is the "never" threshold on the EV.
FLOOR_EV = 1.25
HUMAN_HI = 6      # "very a" on the 1-7 self-report scale (6-7: ~34% of responses)


def human_conditional(labels=None, hi=HUMAN_HI):
    """Human co-occurrence matching the tom_likely question: C[a, b] =
    P(b >= hi | a >= hi) over ESCS respondents, observed (integer) responses
    only (non-integers in the .por are imputed). Also returns N[a, b], the
    respondents with a >= hi and b observed, and base[b] = P(b >= hi)."""
    X = human_members(labels)
    obs = np.isclose(X, np.round(X))
    Hi = ((X >= hi) & obs).astype(float); O = obs.astype(float)
    N = Hi.T @ O
    with np.errstate(invalid="ignore", divide="ignore"):
        C = (Hi.T @ Hi) / N
    base = Hi.sum(0) / O.sum(0)
    return C, N, base


def judge_floor(B, thresh=FLOOR_EV):
    """Share of off-diagonal cells a model answers at the floor (EV < thresh)."""
    off = ~np.eye(len(B), dtype=bool) & np.isfinite(B)
    return float(np.mean(B[off] < thresh))


def judge_floor_table(paths_=None, labels=None, thresh=FLOOR_EV, unreal=0.20, min_n=30):
    """Per-model floor index plus a realism check against human co-occurrence.
    paths_: *_tom_likely_dir*.npz files (default: every complete one in
    INTROSPECT, prefill reruns included). Columns:
      floor        share of cells at EV < thresh ("never")
      unreal       share of the floor cells where humans say otherwise:
                   P(b >= 6 | a >= 6) >= `unreal` (with >= min_n very-a respondents)
      human_p      median human conditional on the floor cells
      lift         median human conditional / base rate of b, floor cells
                   (< 1 = humans also show avoidance; ~1 = independent)
      human_r      implied-phi congruence with level-removed HUMAN
    """
    import pandas as pd
    labels = labels or load.adjectives()
    paths_ = paths_ or sorted(glob.glob(str(paths.INTROSPECT / "*_tom_likely_dir*.npz")))
    C, N, base = human_conditional(labels)
    H = level_removed("HUMAN", "respondents", human_members(labels))
    off = ~np.eye(len(labels), dtype=bool)
    good = off & (N >= min_n) & np.isfinite(C)
    rows = {}
    for p in paths_:
        if p.endswith("_smoke.npz"):
            continue
        B = judge_B(p, labels)
        if B is None or np.isnan(B[off]).mean() > .01:
            continue
        name = os.path.basename(p).replace("_tom_likely_dir", "").replace(".npz", "")
        fl = (B < thresh) & good
        cf = C[fl]; lift = (C / base[None, :])[fl]
        rows[name] = {"floor": judge_floor(B, thresh),
                      "unreal": float(np.mean(cf >= unreal)) if fl.any() else np.nan,
                      "human_p": float(np.median(cf)) if fl.any() else np.nan,
                      "lift": float(np.median(lift)) if fl.any() else np.nan,
                      "human_r": congruence(double_center(judge_phi(B)), H)}
    return pd.DataFrame(rows).T.sort_values("floor", ascending=False)


# ENACT roster (2026-12-05): explicit, like JUDGE. The cohort-10 live in
# enact_mid/; the wide full-recipe chain (pda_wide, 14-34B) is packaged to
# enact_mid_wide/ by package_vectors.py --src pda_wide --out enact_mid_wide.
# The paper channel stays the 10 until the n = 10 vs 20 check is decided.
ENACT_ROSTER_10 = ("Aya", "Gemma12", "Gemma27", "gemma3", "llama3.2", "Llama8",
                   "phi4", "qwen2.5", "Qwen32", "Qwen7")
ENACT_WIDE = ("01-ai_Yi-1.5-34B-Chat", "allenai_OLMo-2-0325-32B-Instruct",
              "CohereLabs_aya-expanse-32b", "google_gemma-2-27b-it", "google_gemma-4-31B-it",
              "microsoft_phi-4", "mistralai_Mistral-Small-24B-Instruct-2501",
              "Qwen_Qwen2.5-14B-Instruct", "Qwen_Qwen3-14B", "Qwen_Qwen3.8-27B")
# The 29-model expansion (2026-12-13): JUDGE + SELF + REPRESENT models with no
# ENACT, run at 3 framings x 4 questions (pda_expand/, packaged to
# enact_mid_expand/). Includes Phi-3-medium, the gate's known non-enactor;
# inclusion waits on the gate (judge-centered room gain >= 1.0).
ENACT_EXPAND = ("01-ai_Yi-1.5-6B-Chat", "01-ai_Yi-1.5-9B-Chat", "allenai_Llama-3.1-Tulu-3-8B", "allenai_OLMo-2-1124-13B-Instruct", "CohereLabs_c4ai-command-r7b-12-2024", "google_gemma-2-2b-it", "google_gemma-2-9b-it", "google_gemma-3-1b-it", "google_gemma-7b-it", "HuggingFaceH4_zephyr-7b-beta", "ibm-granite_granite-3.1-8b-instruct", "ibm-granite_granite-3.3-8b-instruct", "meta-llama_Meta-Llama-3-8B-Instruct", "microsoft_Phi-3-medium-4k-instruct", "microsoft_Phi-3.5-mini-instruct", "mistralai_Ministral-8B-Instruct-2410", "mistralai_Mistral-7B-Instruct-v0.1", "mistralai_Mistral-7B-Instruct-v0.3", "mistralai_Mistral-Nemo-Instruct-2407", "Qwen_Qwen1.5-7B-Chat", "Qwen_Qwen2-7B-Instruct", "Qwen_Qwen2.5-0.5B-Instruct", "Qwen_Qwen2.5-1.5B-Instruct", "Qwen_Qwen3-8B", "THUDM_glm-4-9b-chat-hf", "tiiuae_falcon-mamba-7b-instruct", "tiiuae_Falcon3-10B-Instruct", "tiiuae_Falcon3-3B-Instruct", "tiiuae_Falcon3-7B-Instruct")
ENACT_ROSTER = ENACT_ROSTER_10
# gate applied 2026-12-14 (judge-centered room gain >= 1.0, offsets from the 20):
# fails Phi-3-medium, Qwen2.5-0.5B, Qwen2.5-1.5B. n = 46; NOT the default until rgb adopts it
ENACT_GATE_FAIL = ("Qwen_Qwen2.5-0.5B-Instruct", "Qwen_Qwen2.5-1.5B-Instruct", "microsoft_Phi-3-medium-4k-instruct")
ENACT_GATED = ENACT_ROSTER_10 + ENACT_WIDE + tuple(m for m in ENACT_EXPAND if m not in ENACT_GATE_FAIL)


def enact_path(stem):
    """A roster model's packaged mid-layer persona vectors."""
    for d in (paths.ENACT_MID, paths.ENACT_MID.parent / "enact_mid_wide", paths.ENACT_MID.parent / "enact_mid_expand"):
        if (d / f"{stem}.npz").exists():
            return d / f"{stem}.npz"
    return paths.ENACT_MID / f"{stem}.npz"


def enact_members(labels=None, roster=None):
    """Per-model persona-vector cosine matrices; returns (mats, names).
    roster: model stems (default ENACT_ROSTER; ENACT_ROSTER_10 + ENACT_WIDE for n = 20)."""
    labels = labels or load.adjectives()
    mats, names = [], []
    for m in (roster or ENACT_ROSTER):
        ze = np.load(enact_path(m), allow_pickle=True)
        ea = [str(a).lower() for a in ze["adjectives"]]
        E = np.asarray(ze["dir"], np.float64)[[ea.index(l) for l in labels]]
        meta = json.load(open(paths.ENACT_META / f"{m}_pda_meta.json"))
        Xe = measures.cos_sim(measures.winsorize(E, np.asarray(meta["massive_dims"], int)))
        mats.append(_zero_diag(Xe))
        names.append(m)
    return np.array(mats), names


def members(channel, labels=None):
    """(kind, X, names): kind is 'respondents' (rows -> correlate) or
    'matrices' (per-model matrices -> average)."""
    labels = labels or load.adjectives()
    if channel == "HUMAN":
        return "respondents", human_members(labels), None
    if channel == "SELF":
        X, names = self_members(labels)
        return "respondents", X, names
    fn = {"REPRESENT": represent_members, "JUDGE": judge_members, "ENACT": enact_members}[channel]
    X, names = fn(labels)
    return "matrices", X, names


def cohort_matrix(kind, X):
    """Cohort 525 matrix from members: correlate respondents, or average matrices."""
    if kind == "respondents":
        return _zero_diag(np.corrcoef(np.asarray(X, float).T))
    return np.asarray(X, np.float64).mean(0)


def channel_matrices(labels=None, with_members=False):
    """Dict of the five cohort matrices (zero-diagonal, raw units).
    with_members=True also returns {channel: (kind, X, names)}."""
    labels = labels or load.adjectives()
    mem = {c: members(c, labels) for c in CHANNELS}
    mats = {c: cohort_matrix(mem[c][0], mem[c][1]) for c in CHANNELS}
    return (mats, mem) if with_members else mats


def blockify(M, which="blocks44"):
    return facets.block(M, facets.clusters(which)).values


def congruence(A, B):
    """Off-diagonal Pearson r between two square matrices."""
    m = ~np.eye(len(A), dtype=bool)
    return float(np.corrcoef(np.asarray(A)[m], np.asarray(B)[m])[0, 1])


# ---- paper-facing summaries (data only; presentation lives in the paper) ----

# All five on the unit diagonal (rgb 2026-10-18). JUDGE was "zero" until then;
# the Higham-repaired JUDGE (nearest correlation matrix per model, mean, then
# double-centered) is a near-valid correlation matrix (min eig -0.09) with the
# same PC1 (cos .999) and the same unit-diagonal share (.178 vs .178), while
# the zero-diagonal share was deflated by incoherence mass (.26 -> .31 after
# repair): a trace-zero matrix pays for every unit of negative mass with a
# unit of spurious positive mass in the denominator. "zero" stays available.
SHARE_DIAG = {"HUMAN": "ones", "SELF": "ones", "REPRESENT": "ones", "JUDGE": "ones", "ENACT": "ones"}
# Channels whose unit-diagonal matrix is not a valid correlation matrix
# (negative eigenvalues; JUDGE + I has 118, min -7.0). Figures keep a * on
# them (rgb 2026-10-18: "the negative space is still probably unexpected").
NOT_PSD = ("JUDGE",)
NOT_PSD_NOTE = ("* not a valid correlation matrix (negative eigenvalues); "
                "its PC1 share matches that of its nearest correlation matrix")


def spectrum_share(w, diag="ones"):
    """Eigenvalue shares from the ZERO-diagonal spectrum w (descending order
    not required). diag="ones": unit diagonal restored (w + 1) over its trace
    n, i.e. the textbook percent of item variance (for a non-PSD matrix such
    as raw JUDGE the trace keeps negative mass out of the denominator; it
    equals the share of the Higham-repaired matrix, see SHARE_DIAG).
    diag="zero": share of the positive part of the zero-diagonal spectrum.
    (rgb 2026-10-11: zero-diagonal shares were being read as percent of
    variance; HUMAN PC1 .31 zero-diag vs .16 ones-diag.)"""
    w = np.asarray(w, float)
    if diag == "ones":
        w1 = w + 1.0
        return w1 / w1.sum()          # trace = n (was the positive part; same for PSD)
    return w / w[w > 0].sum()


def top_component(M, labels, ref="kind", diag="ones"):
    """The component residual() removes: the largest eigenvalue of the
    similarity matrix AS IS (as_is: a zero-diagonal input gets its unit
    diagonal back), signed so `ref` loads positive. Returns (loadings,
    eigenvalue, share = eigenvalue / trace, the percent of item variance).
    (rgb 2026-12-08; before, the zero-diagonal matrix's largest |eigenvalue|.
    `diag` is kept for call compatibility and ignored.)"""
    A = as_is(M)
    w, V = np.linalg.eigh(A); k = np.argmax(w); v = V[:, k]
    return v * np.sign(v[labels.index(ref)]), float(w[k]), float(w[k] / np.trace(A))


def top_loaded(v, labels, k=10):
    """The k highest- and k lowest-loading adjectives on direction v (one
    loading per label: an eigenvector, a joint axis, a norm vector).
    DataFrame with rank rows 1..k and columns pos, pos_load, neg, neg_load."""
    import pandas as pd
    v = np.asarray(v, float); o = np.argsort(v)
    hi, lo = o[::-1][:k], o[:k]
    return pd.DataFrame({"pos": [labels[i] for i in hi], "pos_load": v[hi],
                         "neg": [labels[i] for i in lo], "neg_load": v[lo]},
                        index=pd.RangeIndex(1, k + 1, name="rank"))


def pc_top_loaded(n_pcs=5, k=10, which="level", labels=None, mem=None):
    """top_loaded for the leading PCs of every channel's cohort matrix.
    which: "raw", "level" (level removed, the default) or "top" (level and
    top removed, so pc1 here is the second component of "level"). PCs are
    the largest eigenvalues of the as-is matrix (diagonal kept); PC1 is signed so
    "kind" loads positive (as top_component), later PCs so their longer tail
    is positive (sum of cubed loadings > 0). Returns a long DataFrame
    indexed (channel, pc, rank) with share (spectrum_share, SHARE_DIAG) and
    the top_loaded columns, plus unique_pos / unique_neg: words specific to
    this PC (as scripts/battery_pcs.py): among the 20% largest |loadings| on
    it, ranked by purity |v_j| / sqrt(sum over the n_pcs PCs of v^2), so a
    word that loads on every leading PC drops out. (Cross-channel
    specificity, PC1 loadings beyond the other four channels' mean, is
    pc1_summary's unique_pos / unique_neg.)"""
    import pandas as pd
    labels = labels or load.adjectives()
    mem = mem or {c: members(c, labels) for c in CHANNELS}
    M = {"raw": lambda: {c: as_is(cohort_matrix(mem[c][0], mem[c][1])) for c in CHANNELS},
         "level": lambda: channel_level_removed(labels, mem, keep_diag=True),
         "top": lambda: channel_residuals(labels, mem, keep_diag=True)}[which]()
    total = ({c: np.trace(L) for c, L in channel_level_removed(labels, mem, keep_diag=True).items()}
             if which == "top" else None)
    rows = []
    for c in CHANNELS:
        # as is (rgb 2026-12-08): eigenvectors of the similarity matrix with its
        # diagonal, so "top" PC k is exactly "level" PC k+1; share = eigenvalue /
        # trace of the level-removed matrix (percent of item variance, all three)
        A = M[c]; w, V = np.linalg.eigh(A); o = np.argsort(w)[::-1]
        share = w / (total[c] if total else np.trace(A))
        Vk = V[:, o[:n_pcs]]; norm = np.sqrt((Vk ** 2).sum(1)) + 1e-12
        for j in range(n_pcs):
            v = V[:, o[j]]
            v = v * (np.sign(v[labels.index("kind")]) if j == 0 and which != "top"
                     else np.sign((v ** 3).sum()))
            t = top_loaded(v, labels, k).reset_index()
            big = np.abs(v) >= np.percentile(np.abs(v), 80); pur = np.abs(v) / norm
            for side, sgn in (("unique_pos", 1), ("unique_neg", -1)):
                idx = np.where(big & (sgn * v > 0))[0]; idx = idx[np.argsort(-pur[idx])][:k]
                t[side] = [labels[i] for i in idx] + [None] * (k - len(idx))
            t.insert(0, "share", float(share[o[j]])); t.insert(0, "pc", j + 1); t.insert(0, "channel", c)
            rows.append(t)
    return pd.concat(rows).set_index(["channel", "pc", "rank"])


def congruence_table(which="level", labels=None, mem=None):
    """5x5 DataFrame of off-diagonal Pearson congruence on the full 525
    matrices. which: "raw" (native coefficients), "level" (level removed),
    "top" (level & top removed)."""
    import pandas as pd
    labels = labels or load.adjectives()
    mem = mem or {c: members(c, labels) for c in CHANNELS}
    M = {"raw": lambda: {c: cohort_matrix(mem[c][0], mem[c][1]) for c in CHANNELS},
         "level": lambda: channel_level_removed(labels, mem),
         "top": lambda: channel_residuals(labels, mem)}[which]()
    return pd.DataFrame([[congruence(M[a], M[b]) if a != b else 1.0 for b in CHANNELS] for a in CHANNELS],
                        index=CHANNELS, columns=CHANNELS)


def pc1_summary(labels=None, mem=None, n_splits=20, k_words=6, k_unique=5, seed=0):
    """Is top removal removing the same thing in every channel? Computed on the
    level-removed 525 matrices. Returns a dict:
      cos        5x5 DataFrame, signed cosines between channels' PC1 loadings
      loadings   DataFrame adjectives x channels
      share      Series, PC1 share (spectrum_share, diag=SHARE_DIAG: percent of
                 item variance; JUDGE positive spectrum)
      stability  Series, mean |cos| between PC1s of random member halves
      r_others   Series, r of each channel's loadings with the mean of the other four
      top_pos / top_neg          {channel: [adjectives]}, highest / lowest loadings
      unique_pos / unique_neg    {channel: [adjectives]}, largest +/- residuals after
                                 regressing on the mean of the other four channels
    """
    import pandas as pd
    labels = labels or load.adjectives(); n = len(labels)
    mem = mem or {c: members(c, labels) for c in CHANNELS}
    LV = channel_level_removed(labels, mem, keep_diag=True)
    P, share = {}, {}
    for c in CHANNELS:
        P[c], _, share[c] = top_component(LV[c], labels, diag=SHARE_DIAG[c])
    rng = np.random.default_rng(seed); stab = {}
    for c in CHANNELS:
        kind, X = mem[c][0], mem[c][1]; N = X.shape[0]; cs = []
        for _ in range(n_splits):
            p = rng.permutation(N); a, b = p[: N // 2], p[N // 2:]
            cs.append(abs(top_component(level_removed(c, kind, X[a], True), labels)[0]
                          @ top_component(level_removed(c, kind, X[b], True), labels)[0]))
        stab[c] = float(np.mean(cs))
    top = lambda v, k, s: [labels[i] for i in np.argsort(s * v)[::-1][:k]]
    out = dict(cos=pd.DataFrame([[float(P[a] @ P[b]) for b in CHANNELS] for a in CHANNELS], index=CHANNELS, columns=CHANNELS),
               loadings=pd.DataFrame(P, index=labels), share=pd.Series(share), stability=pd.Series(stab),
               r_others={}, top_pos={}, top_neg={}, unique_pos={}, unique_neg={})
    for c in CHANNELS:
        others = np.mean([P[o] for o in CHANNELS if o != c], 0)
        Q = np.c_[np.ones(n), others]; res = P[c] - Q @ np.linalg.lstsq(Q, P[c], rcond=None)[0]
        out["r_others"][c] = float(np.corrcoef(P[c], others)[0, 1])
        out["top_pos"][c], out["top_neg"][c] = top(P[c], k_words, 1), top(P[c], k_words, -1)
        out["unique_pos"][c], out["unique_neg"][c] = top(res, k_unique, 1), top(res, k_unique, -1)
    out["r_others"] = pd.Series(out["r_others"])
    return out


def desirability_summary(labels=None, mem=None, joint_k=6, n_boot=2000, seed=0):
    """Is the top component desirability? Correlation of each channel's top
    component (level-removed matrices) and of the joint-diagonalization axis 1
    (paths.JOINT_DIAG / joint_diag_k{joint_k}.npz) with independent norms:
    Hampson et al. (1987) British SDY, 263 of the 525 terms (load.hampson_sdy).
    Signs oriented so r > 0. DataFrame indexed by channel + "JOINT":
      r, lo, hi    Pearson r and 95% word-bootstrap interval
      n            adjectives in the overlap
    (rgb 2026-10-24; paper_notes G.)"""
    import pandas as pd
    labels = labels or load.adjectives()
    mem = mem or {c: members(c, labels) for c in CHANNELS}
    sdy = load.hampson_sdy(); low = [a.lower() for a in labels]
    ii = np.array([i for i, a in enumerate(low) if a in sdy.index])
    s = sdy.loc[[low[i] for i in ii]].values
    L = channel_level_removed(labels, mem, keep_diag=True)
    vecs = {c: top_component(L[c], labels)[0] for c in CHANNELS}
    vecs["JOINT"] = np.load(paths.JOINT_DIAG / f"joint_diag_k{joint_k}.npz")["Q"][:, 0]
    rng = np.random.default_rng(seed)
    boots = [rng.integers(0, len(s), len(s)) for _ in range(n_boot)]
    rows = {}
    for c, v in vecs.items():
        v = v[ii]; v = v * np.sign(np.corrcoef(v, s)[0, 1])
        bs = [np.corrcoef(v[b], s[b])[0, 1] for b in boots]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows[c] = {"r": np.corrcoef(v, s)[0, 1], "lo": lo, "hi": hi, "n": len(s)}
    return pd.DataFrame(rows).T.astype({"n": int})


def level_removal_summary(labels=None, mem=None, channels=("HUMAN", "SELF", "JUDGE")):
    """What level removal does, per channel (rgb 2026-10-18: harmless for
    HUMAN, removes nonsense for SELF, a design choice for JUDGE). DataFrame
    indexed by channel:
      n                      members (respondents / models)
      method                 LEVEL recipe ("rows" = row-center, "double" = Gower)
      rowmean_var_frac       share of item variance due to respondent means
                             (respondent channels only)
      mean_offdiag_raw/level mean off-diagonal entry before / after
      cos_rawpc1_ones        |cos| of the raw top component with the all-ones
                             (level) direction
      cos_rawpc1_levelpc1    |cos| of raw vs level-removed top component
      pc1_share_raw/level    top-component share (spectrum_share, SHARE_DIAG)
      congruence             off-diagonal r, raw vs level removed (blind to a
                             uniform shift -- do not use it alone)
    REPRESENT and ENACT have no level step (LEVEL "none")."""
    import pandas as pd
    labels = labels or load.adjectives(); n = len(labels)
    mem = mem or {c: members(c, labels) for c in CHANNELS}
    off = ~np.eye(n, dtype=bool); one = np.ones(n) / np.sqrt(n); rows = {}
    for c in channels:
        kind, X = mem[c][0], np.asarray(mem[c][1], float)
        raw, lvl = cohort_matrix(kind, X), level_removed(c, kind, X)
        v_raw, _, sh_raw = top_component(raw, labels)
        v_lvl, _, sh_lvl = top_component(level_removed(c, kind, X, True), labels)
        r = dict(n=len(X), method=LEVEL[c], rowmean_var_frac=np.nan,
                 mean_offdiag_raw=raw[off].mean(), mean_offdiag_level=lvl[off].mean(),
                 cos_rawpc1_ones=abs(v_raw @ one), cos_rawpc1_levelpc1=abs(v_raw @ v_lvl),
                 pc1_share_raw=sh_raw, pc1_share_level=sh_lvl, congruence=congruence(raw, lvl))
        if kind == "respondents":
            Xc = X - X.mean(0)
            r["rowmean_var_frac"] = n * Xc.mean(1).var() / Xc.var(0).sum()
        rows[c] = r
    return pd.DataFrame(rows).T


def mantel_p(A, B, perms=1000, seed=0):
    """One-sided Mantel permutation p for off-diagonal congruence: relabel B's
    rows and columns together. Floor is 1 / (perms + 1)."""
    rng = np.random.default_rng(seed)
    obs = congruence(A, B); k = len(A); m = ~np.eye(k, dtype=bool); a = np.asarray(A)[m]
    hits = sum(np.corrcoef(a, np.asarray(B)[np.ix_(p, p)][m])[0, 1] >= obs
               for p in (rng.permutation(k) for _ in range(perms)))
    return (hits + 1) / (perms + 1)
