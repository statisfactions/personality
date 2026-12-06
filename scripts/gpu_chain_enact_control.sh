#!/bin/bash
# Gate control (2026-12-05): after the enactability chain, judge the known
# non-enactor Phi-3-medium on its medoid-arm rollouts (44 medoids + default)
# with the same three judges, then hand off to gpu_chain_enact_next.sh.
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8 PYTHONPATH=scripts HF_HUB_OFFLINE=1
while pgrep -f gpu_chain_enactability.sh > /dev/null; do sleep 60; done
M=microsoft_Phi-3-medium-4k-instruct
for J in Qwen7 Llama8 Gemma12; do
  echo "--- enactability control ${M}_medoids judge $J $(date)" >> tmp/logs/gpu_chain.log
  .venv/bin/python scripts/judge_enactability.py --model ${M}_medoids --judge $J --v2 --batch 16 \
    --texts results/persona_vectors/medoids15/${M}_medoids15_texts.json >> tmp/logs/enactability_${M}_medoids__${J}.log 2>&1 \
    || echo "FAILED enactability control $J" >> tmp/logs/gpu_chain.log
done
exec scripts/gpu_chain_enact_next.sh
