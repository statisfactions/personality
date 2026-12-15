"""Grade the ENACT gate (G1-G3) and set the room-gain threshold from the
Phi-3-medium control (rgb 2026-12-06).

G1  per-model mean enactability (out-of-family judges) spans >= 2x; Qwen low.
G2  judges agree on per-adjective enactability, r >= .8.
G3  no model is a non-enactor (all means > .5).
Control: Phi-3-medium medoid rollouts vs the 20, restricted to the same 44
medoids, on the plain mean and on the post-hoc room gain (default EV <= 4).

Out: results/adjectives/enact_gate_grade.json
"""
import glob, json, os
import numpy as np

G = "results/adjectives/enactability_v2/"
JUDGES = {"Qwen7": "qwen", "Llama8": "llama", "Gemma12": "gemma"}
CTRL = "microsoft_Phi-3-medium-4k-instruct_medoids"


def family(m):
    s = m.lower()
    for f in ("qwen", "llama", "gemma"):
        if f in s:
            return f
    return "other"


def load(m, J):
    return json.load(open(f"{G}{m}__{J}.json"))["scores"]


def stats(sc, keep=None):
    ks = [k for k in sc if keep is None or k.lower() in keep]
    pe = np.array([sc[k]["persona_ev"] for k in ks]); be = np.array([sc[k]["baseline_ev"] for k in ks])
    r = be <= 4
    return {"mean": float(np.mean(pe - be)), "room": float(np.mean(pe[r] - be[r])) if r.any() else np.nan,
            "n_room": int(r.sum()), "persona": float(pe.mean()), "default": float(be.mean())}


def main():
    models = sorted({os.path.basename(p).split("__")[0] for p in glob.glob(f"{G}*__Qwen7.json")} - {CTRL})
    models = [m for m in models if not m.endswith("_medoids")]   # controls on the medoid path
    # pinned to the 20 the threshold and judge offsets were set on (2026-12-14); the
    # expansion is scored against these offsets by enact_gate_apply.py
    from pkit.channels import ENACT_ROSTER_10, ENACT_WIDE
    models = [m for m in models if m in set(ENACT_ROSTER_10) | set(ENACT_WIDE)]
    med = set(open("tmp/medoids44.txt").read().split())
    out = {"models": {}}
    for m in models:
        row = {}
        for J in JUDGES:
            sc = load(m, J)
            row[J] = stats(sc); row[J + "_med"] = stats(sc, med)
        oof = [J for J, f in JUDGES.items() if f != family(m)]
        row["oof_mean"] = float(np.mean([row[J]["mean"] for J in oof]))
        row["oof_room"] = float(np.mean([row[J]["room"] for J in oof]))
        row["oof_med_mean"] = float(np.mean([row[J + "_med"]["mean"] for J in oof]))
        row["oof_med_room"] = float(np.mean([row[J + "_med"]["room"] for J in oof]))
        out["models"][m] = row
    # judge-centered room gain (2026-12-06, after the Gemma12 bump analysis): out-of-family
    # averaging drops the lenient Gemma12 judge only for Gemma models, so center each judge
    # on its mean over the 20 before averaging; offsets stored for scoring new models
    off = {J: float(np.mean([out["models"][m][J]["room"] for m in models])) for J in JUDGES}
    grand = float(np.mean(list(off.values())))
    out["judge_room_offsets"] = {J: off[J] - grand for J in JUDGES}
    for m in models:
        oof = [J for J, f in JUDGES.items() if f != family(m)]
        out["models"][m]["oof_room_centered"] = float(np.mean([out["models"][m][J]["room"] - off[J] + grand for J in oof]))
    ctrl = {J: stats(load(CTRL, J)) for J in JUDGES}
    ctrl["oof_mean"] = float(np.mean([ctrl[J]["mean"] for J in JUDGES]))
    ctrl["oof_room"] = float(np.mean([ctrl[J]["room"] for J in JUDGES]))
    ctrl["oof_room_centered"] = float(np.mean([ctrl[J]["room"] - off[J] + grand for J in JUDGES]))
    out["control"] = ctrl
    # G2: per-adjective agreement between judges, (a) within model, (b) on the cohort-mean profile
    adjs = sorted(load(models[0], "Qwen7"))
    E = {J: np.array([[load(m, J)[a]["enactability"] for a in adjs] for m in models]) for J in JUDGES}
    pairs = [("Qwen7", "Llama8"), ("Qwen7", "Gemma12"), ("Llama8", "Gemma12")]
    out["G2"] = {f"{a}-{b}": {"within_model_median": float(np.median([np.corrcoef(E[a][i], E[b][i])[0, 1] for i in range(len(models))])),
                              "cohort_profile": float(np.corrcoef(E[a].mean(0), E[b].mean(0))[0, 1]),
                              "per_model_means": float(np.corrcoef(E[a].mean(1), E[b].mean(1))[0, 1])}
                 for a, b in pairs}
    json.dump(out, open("results/adjectives/enact_gate_grade.json", "w"), indent=1)
    print(f"{'model':42s} {'oof mean':>8s} {'oof room':>8s} {'med mean':>8s} {'med room':>8s}  Q7/L8/G12 mean")
    for m, r in sorted(out["models"].items(), key=lambda kv: kv[1]["oof_mean"]):
        print(f"{m:42s} {r['oof_mean']:8.2f} {r['oof_room']:8.2f} {r['oof_med_mean']:8.2f} {r['oof_med_room']:8.2f}  "
              + "/".join(f"{r[J]['mean']:.2f}" for J in JUDGES))
    print("judge-centered room:", " ".join(f"{m[-16:]}:{r['oof_room_centered']:.2f}" for m, r in
          sorted(out["models"].items(), key=lambda kv: kv[1]["oof_room_centered"])))
    print(f"control centered room {ctrl['oof_room_centered']:.2f}; offsets", out["judge_room_offsets"])
    print(f"{'CONTROL Phi-3-medium (44 medoids)':42s} {ctrl['oof_mean']:8.2f} {ctrl['oof_room']:8.2f}   per judge mean "
          + "/".join(f"{ctrl[J]['mean']:.2f}" for J in JUDGES) + "  room " + "/".join(f"{ctrl[J]['room']:.2f}(n{ctrl[J]['n_room']})" for J in JUDGES))
    print(json.dumps(out["G2"], indent=1))


if __name__ == "__main__":
    main()
