#!/bin/zsh
# Reruns the two Beemo benchmarks after run_all.sh finishes; they need pandas, which .venv lacks.
cd /Users/dbreunig/Development/cmpnd/dspy-question-decompose
while pgrep -f run_all.sh > /dev/null; do sleep 10; done
L=experiments/rerun_logs
for m in model expert_edited; do
  python experiments/beemo/run_user.py $m > $L/beemo_$m.log 2>&1; echo "done beemo_$m $?"
done
