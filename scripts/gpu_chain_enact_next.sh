#!/bin/bash
# ENACT expansion queue (rgb 2026-12-05), runs after gpu_chain_enactability.sh:
#  1. observer-report pilot: 3 raters x 9 targets (observer_report_pilot.py)
#  2. register test: MT-Bench battery (extract_persona_vectors --question-set
#     mtbench), 3 framings x 12 questions, on the three small cohort-10 models
#     whose advice-register ENACT exists (llama3.2, qwen2.5, gemma3)
#  3. ENACT roster expansion at the reduced design, 3 framings x 4 questions
#     (enact_subsample_curve: disjoint-run r .95, cohort r .99), models from
#     tmp/enact_expand_todo.txt (stage skipped if the file is absent)
# Resumable (skips finished outputs); pause: touch tmp/enact_pause.
cd "$(dirname "$0")/.."
L=tmp/logs; PY=".venv/bin/python"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8 PYTHONPATH=scripts HF_HUB_OFFLINE=1
pause() { while [ -f tmp/enact_pause ]; do sleep 60; done; }
while pgrep -f gpu_chain_enactability.sh > /dev/null; do sleep 120; done

echo "=== observer pilot start $(date)" >> $L/gpu_chain.log
TARGETS=$($PY -c "import sys; sys.path.insert(0,'scripts'); import observer_report_pilot as o; print(' '.join(t for v in o.TARGETS.values() for t in v))")
for R in Qwen7 Llama8 Gemma12; do
  for T in $TARGETS; do
    pause; echo "--- observer $T rater $R $(date)" >> $L/gpu_chain.log
    caffeinate -i $PY -u scripts/observer_report_pilot.py --target $T --rater $R >> $L/observer_${T}__${R}.log 2>&1 \
      || echo "--- observer FAILED $T $R $(date)" >> $L/gpu_chain.log
  done
done

echo "=== register (mtbench) start $(date)" >> $L/gpu_chain.log
OUT=results/persona_vectors/pda_register
for m in llama3.2 qwen2.5 gemma3; do
  [ -f "$OUT/${m}_mtbench_report.json" ] && continue
  pause; echo "--- register mtbench $m $(date)" >> $L/gpu_chain.log
  caffeinate -i $PY -u scripts/extract_persona_vectors.py --model "$m" --pda --question-set mtbench --tag mtbench \
    --n-sys 3 --n-questions 12 --rollouts 1 --avg-window 60 --acts-stride 4 --gen-batch 20 --out $OUT \
    >> $L/enact_register_${m}.log 2>&1 || echo "--- register FAILED $m $(date)" >> $L/gpu_chain.log
done

if [ -f tmp/enact_expand_todo.txt ]; then
  echo "=== enact expand start $(date)" >> $L/gpu_chain.log
  OUT=results/persona_vectors/pda_expand
  while true; do
    m=$(grep -v '^\s*$' tmp/enact_expand_todo.txt | while read -r x; do fs=$(echo "$x" | tr / _); [ -f "$OUT/${fs}_pda_report.json" ] || [ -f "$OUT/${fs}.failed" ] || { echo "$x"; break; }; done)
    [ -z "$m" ] && break
    fs=$(echo "$m" | tr / _); pause
    echo "--- enact-expand $m $(date)" >> $L/gpu_chain.log
    caffeinate -i $PY -u scripts/extract_persona_vectors.py --model "$m" --pda \
      --n-sys 3 --n-questions 4 --rollouts 1 --avg-window 60 --acts-stride 4 \
      --gen-batch 20 --out $OUT >> $L/enact_expand_${fs}.log 2>&1 \
      || { echo "--- enact-expand FAILED ($?) $m $(date)" >> $L/gpu_chain.log; touch "$OUT/${fs}.failed"; }
  done
fi
echo "=== enact next queue done $(date)" >> $L/gpu_chain.log
