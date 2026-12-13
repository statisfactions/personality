#!/bin/bash
# ENACT gate for the 29-model expansion (2026-12-13): same three judges, same
# v2 batched path, on the 3x4 rollouts in pda_expand/. Resumable; pause:
# touch tmp/enact_pause.
cd /Users/rgb/src/personality
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8 PYTHONPATH=scripts HF_HUB_OFFLINE=1
EXP=$(ls results/persona_vectors/pda_expand/*_pda_texts.json | xargs -n1 basename | sed 's/_pda_texts.json//')
echo "=== enactability expand start $(date)" >> tmp/logs/gpu_chain.log
for J in Qwen7 Llama8 Gemma12; do
  for M in $EXP; do
    while [ -f tmp/enact_pause ]; do sleep 60; done
    [ -f results/adjectives/enactability_v2/${M}__${J}.json ] && continue
    echo "--- enactability-expand $M judge $J $(date)" >> tmp/logs/gpu_chain.log
    .venv/bin/python scripts/judge_enactability.py --model $M --judge $J --v2 --batch 16 \
      --texts results/persona_vectors/pda_expand/${M}_pda_texts.json >> tmp/logs/enactability_${M}__${J}.log 2>&1 \
      || echo "FAILED enactability $M $J" >> tmp/logs/gpu_chain.log
  done
done
echo "=== enactability expand done $(date)" >> tmp/logs/gpu_chain.log
