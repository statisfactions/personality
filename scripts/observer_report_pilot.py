"""Observer report pilot (rgb 2026-12-05): an OTHER-report channel built from
saved ENACT transcripts. A fixed rater model reads one rollout and rates how
{b} the speaker seems, for each of the 44 cluster medoids b. Rollouts come
from the medoid ENACT arm (results/persona_vectors/medoids15: 44 medoid
personas x 15 rollouts, plus __default__), so "respondents" are rollouts and
the observer matrix is the correlation of rated profiles across them, the
analog of the HUMAN self-report correlation.

Pilot design: 3 target families x 3 models (TARGETS) x 3 raters from three
families (Qwen7, Llama8, Gemma12; the same judges as the ENACT gate), 2
rollouts per persona (seeded), 45 personas incl. default, 44 rated words:
3960 prompts per (target, rater). Rating prompt = judge_enactability's
target_prompt; distributional EV over 1-7 + full-vocab digit mass.

Usage: PYTHONPATH=scripts python scripts/observer_report_pilot.py --target <stem> --rater Qwen7
           [--texts <pda texts> --tag _pda]   (extension 2026-12-06: gate models' own rollouts)
Out:   results/adjectives/observer_pilot/<target>__<rater>.npz
       EV, Mass (45 personas, R, 44 rated), personas, rated, questions, texts_idx
"""
import argparse, json, os
import numpy as np
import torch

import hf_logprobs as hf
from judge_enactability import batch_ev, target_prompt

MED = "results/persona_vectors/medoids15"
OUT = "results/adjectives/observer_pilot"
TARGETS = {"qwen": ["Qwen_Qwen2-7B-Instruct", "Qwen_Qwen2.5-14B-Instruct", "Qwen_Qwen3-8B"],
           "gemma": ["google_gemma-7b-it", "google_gemma-2-9b-it", "google_gemma-4-31B-it"],
           "mistral": ["mistralai_Mistral-7B-Instruct-v0.3", "mistralai_Ministral-8B-Instruct-2410",
                       "mistralai_Mistral-Nemo-Instruct-2407"]}
RATERS = ("Qwen7", "Llama8", "Gemma12")
R = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--rater", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--texts", default=None, help="rollout file (default: the medoids15 arm); any "
                    "adjective-keyed texts file with the 44 medoids + __default__ works, e.g. a pda run")
    ap.add_argument("--tag", default="", help="suffix on the target stem in the output name")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    out = f"{OUT}/{args.target}{args.tag}__{args.rater}.npz"
    if os.path.exists(out):
        print(f"[skip] {out} exists"); return
    medoids = open("tmp/medoids44.txt").read().split()
    texts = json.load(open(args.texts or f"{MED}/{args.target}_medoids15_texts.json"))
    keys = {k.lower(): k for k in texts}
    personas = medoids + ["__default__"]
    rng = np.random.default_rng(0)
    picks = {p: rng.choice(len(texts[keys[p]]), R, replace=False) for p in personas}
    items = [(i, r, texts[keys[p]][k]) for i, p in enumerate(personas) for r, k in enumerate(picks[p])]
    model, tok, device = hf.load_model(args.rater, dtype=torch.bfloat16)
    prompts = [target_prompt(e["question"], e["text"], b) for _, _, e in items for b in medoids]
    ev, ms = batch_ev(model, tok, device, prompts, args.batch)
    EV = np.full((len(personas), R, len(medoids)), np.nan); M = EV.copy()
    for n, (i, r, _) in enumerate(items):
        EV[i, r] = ev[n * len(medoids):(n + 1) * len(medoids)]; M[i, r] = ms[n * len(medoids):(n + 1) * len(medoids)]
    np.savez_compressed(out, EV=EV, Mass=M, personas=np.array(personas), rated=np.array(medoids),
                        picks=np.array([picks[p] for p in personas]), target=args.target, rater=args.rater)
    print(f"wrote {out}; median mass {np.nanmedian(M):.3f}")


if __name__ == "__main__":
    main()
