#!/bin/bash
# Task 2 local stages (everything except b3_final, which needs the user's written prediction). Markers -> logs/task2_progress.txt
cd "/home/zain/Desktop/ATML/PA 4"
PY=/home/zain/Desktop/ATML/atml/bin/python
export PYTHONPATH="$PWD"
step() { n=$1; shift
  echo "$(date +%T) START $n" >> logs/task2_progress.txt
  if "$@" >> logs/task2_$n.log 2>&1; then echo "$(date +%T) DONE $n" >> logs/task2_progress.txt
  else echo "$(date +%T) FAILED $n (see logs/task2_$n.log)" >> logs/task2_progress.txt; exit 1; fi; }
step tests      $PY -m unittest tests.test_task2
step partA      $PY -m task2_attention.part_a_operators.bench
step B_verify   $PY -m task2_attention.part_b_mqar.run verify
step C_c1       $PY -m task2_attention.part_c_kv.run_c c1
step C_c5       $PY -m task2_attention.part_c_kv.run_c c5
step C_bench    $PY -m task2_attention.part_c_kv.run_c bench
step C_analyze  $PY -m task2_attention.part_c_kv.analyze
step B_train    $PY -m task2_attention.part_b_mqar.run train
step B_select   $PY -m task2_attention.part_b_mqar.run b3_select
step B_sweep    $PY -m task2_attention.part_b_mqar.run sweep
echo "$(date +%T) ALL_FINISHED (waiting for b3_prediction.txt before b3_final + B analyze)" >> logs/task2_progress.txt
