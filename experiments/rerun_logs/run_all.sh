#!/bin/zsh
# Reruns the eight compile benchmarks one at a time with the current defaults.
cd /Users/dbreunig/Development/cmpnd/dspy-question-decompose
P=.venv/bin/python; [ -x $P ] || P=python
L=experiments/rerun_logs
$P experiments/opspam/run_user.py > $L/opspam.log 2>&1; echo "done opspam $?"
$P experiments/beemo/run_user.py model > $L/beemo_model.log 2>&1; echo "done beemo_model $?"
$P experiments/beemo/run_user.py expert_edited > $L/beemo_expert_edited.log 2>&1; echo "done beemo_expert_edited $?"
$P experiments/ghostbuster/run_user.py > $L/ghostbuster.log 2>&1; echo "done ghostbuster $?"
for t in learned_hands_consumer diversity_5 diversity_6; do
  $P experiments/legalbench/run_user.py $t > $L/$t.log 2>&1; echo "done $t $?"
done
$P experiments/summeval/run_user.py > $L/summeval.log 2>&1; echo "done summeval $?"
