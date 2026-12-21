#!/bin/bash
# Observer extension (rgb 2026-12-06: "families with 3" = in the spirit of the
# gate, i.e. three rater families over the whole target set). Waits for the
# ENACT expansion chain, then the same 3 raters rate:
#   A. the 20 gate models on their own pda rollouts (44 medoids + default) -> <stem>_pda__<R>.npz
#   B. every other model with medoid-arm rollouts                          -> <stem>__<R>.npz
# Resumable (skips finished outputs); pause: touch tmp/enact_pause.
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8 PYTHONPATH=scripts HF_HUB_OFFLINE=1
L=tmp/logs; PV=results/persona_vectors
pause() { while [ -f tmp/enact_pause ]; do sleep 60; done; }
while pgrep -f "gpu_chain_enact_next.sh|gpu_chain_enact_control.sh" > /dev/null; do sleep 120; done
echo "=== observer ext start $(date)" >> $L/gpu_chain.log
for R in Qwen7 Llama8 Gemma12; do
  for f in $PV/*_pda_texts.json $PV/pda_wide/*_pda_texts.json; do
    T=$(basename $f _pda_texts.json); pause
    [ -f results/adjectives/observer_pilot/${T}_pda__${R}.npz ] && continue
    echo "--- observer-ext pda $T rater $R $(date)" >> $L/gpu_chain.log
    .venv/bin/python scripts/observer_report_pilot.py --target $T --tag _pda --texts $f --rater $R \
      >> $L/observer_${T}_pda__${R}.log 2>&1 || echo "FAILED observer-ext $T $R" >> $L/gpu_chain.log
  done
  for f in $PV/medoids15/*_medoids15_texts.json; do
    T=$(basename $f _medoids15_texts.json); pause
    [ -f results/adjectives/observer_pilot/${T}__${R}.npz ] && continue
    echo "--- observer-ext medoids $T rater $R $(date)" >> $L/gpu_chain.log
    .venv/bin/python scripts/observer_report_pilot.py --target $T --rater $R \
      >> $L/observer_${T}__${R}.log 2>&1 || echo "FAILED observer-ext $T $R" >> $L/gpu_chain.log
  done
done
echo "=== observer ext done $(date)" >> $L/gpu_chain.log
