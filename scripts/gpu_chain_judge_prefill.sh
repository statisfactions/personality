#!/bin/bash
# JUDGE rerun with the lead-in pilot's prefill + skip-whitespace readout
# (rgb 2026-11-29: "yes, let's queue it"). The 20 low-mass models that PASSed
# scripts/judge_leadin_pilot.py, smallest first; prefill = calibration pick
# with mass ties re-broken by r (to_try GRADE 2026-11-29). Full directional
# tom_likely matrix to <stem>_tom_likely_dir_pf.npz (the original runs are
# kept). Base-rate query/fit are NOT rerun here.
# tmp/judge_prefill_todo.tsv: model<TAB>prefill; edit to reorder/stop.
# Pause: touch tmp/judge_pause. Status page: scripts/judge_prefill_status.py.
cd "$(dirname "$0")/.."
L=tmp/logs; PY=".venv/bin/python"; OUT=results/adjectives/introspect_full
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8 PYTHONPATH=scripts HF_HUB_OFFLINE=1
echo "=== judge prefill arm start $(date)" >> $L/gpu_chain.log
PAUSE=tmp/judge_pause
while true; do
  while [ -f $PAUSE ]; do sleep 30; done
  line=$(grep -v '^\s*$' tmp/judge_prefill_todo.tsv | while IFS=$'\t' read -r x pf; do fs=$(echo "$x" | tr / _); [ -f "$OUT/${fs}_tom_likely_dir_pf.done" ] || [ -f "$OUT/${fs}.pf_failed" ] || { printf '%s\t%s\n' "$x" "$pf"; break; }; done)
  [ -z "$line" ] && break
  m=$(printf '%s' "$line" | cut -f1); pf=$(printf '%s' "$line" | cut -f2-)
  fs=$(echo "$m" | tr / _)
  echo "--- judge-pf $m [$pf] $(date)" >> $L/gpu_chain.log
  if caffeinate -i $PY -u scripts/adjective_judge_full.py --models "$m" --mode tom_likely --both-directions \
       --prefill "$pf" --skip-ws 2 --tag _pf >> $L/judge_pf_${fs}.log 2>&1; then
    touch "$OUT/${fs}_tom_likely_dir_pf.done"
  elif [ -f $PAUSE ]; then echo "--- judge-pf interrupted by pause $m $(date)" >> $L/gpu_chain.log
  else echo "--- judge-pf FAILED $m $(date)" >> $L/gpu_chain.log; touch "$OUT/${fs}.pf_failed"; fi
done
echo "=== judge prefill arm done $(date)" >> $L/gpu_chain.log
