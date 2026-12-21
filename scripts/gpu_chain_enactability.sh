#!/bin/bash
# ENACT gate (rgb 2026-12-05): judged enactability for every packaged ENACT
# model (cohort-10 + pda_wide 10) by three fixed judges. Same rollout sample
# for every judge (seed 0). Resumable: judge_enactability skips existing
# outputs and resumes from .part files. Pause: touch tmp/enact_pause.
cd /Users/rgb/src/personality
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8 PYTHONPATH=scripts
COHORT="Aya Gemma12 Gemma27 gemma3 llama3.2 Llama8 phi4 qwen2.5 Qwen32 Qwen7"
WIDE=$(ls results/persona_vectors/pda_wide/*_pda_texts.json | xargs -n1 basename | sed 's/_pda_texts.json//')
echo "=== enactability v2 start $(date)" >> tmp/logs/gpu_chain.log
for J in Qwen7 Llama8 Gemma12; do
  for M in $COHORT $WIDE; do
    while [ -f tmp/enact_pause ]; do sleep 60; done
    T=""; [ -f results/persona_vectors/pda_wide/${M}_pda_texts.json ] && T="--texts results/persona_vectors/pda_wide/${M}_pda_texts.json"
    echo "--- enactability $M judge $J $(date)" >> tmp/logs/gpu_chain.log
    .venv/bin/python scripts/judge_enactability.py --model $M --judge $J --v2 --batch 16 $T >> tmp/logs/enactability_${M}__${J}.log 2>&1 \
      || echo "FAILED enactability $M $J" >> tmp/logs/gpu_chain.log
  done
done
echo "=== enactability v2 done $(date)" >> tmp/logs/gpu_chain.log
