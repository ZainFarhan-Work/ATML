#!/bin/bash
# Runs Task 1 stage by stage; after each stage appends results to data.tex and writes a marker line to logs/task1_progress.txt
cd "/home/zain/Desktop/ATML/PA 4"
PY=/home/zain/Desktop/ATML/atml/bin/python
export PYTHONPATH="$PWD"
for s in baseline calibrate p1 p2 nm24 sens_prune p3 q1 q2 sens_quant q3; do
  echo "$(date +%T) START $s" >> logs/task1_progress.txt
  if $PY -m task1_compression.run --stage $s >> logs/task1_$s.log 2>&1; then
    $PY scripts/task1_tex.py $s >> logs/task1_progress.txt 2>&1
    echo "$(date +%T) DONE $s" >> logs/task1_progress.txt
  else
    echo "$(date +%T) FAILED $s (see logs/task1_$s.log)" >> logs/task1_progress.txt; exit 1
  fi
done
$PY -m task1_compression.analyze >> logs/task1_analyze.log 2>&1 && echo "$(date +%T) DONE analyze" >> logs/task1_progress.txt || echo "$(date +%T) FAILED analyze" >> logs/task1_progress.txt
echo "$(date +%T) ALL_FINISHED" >> logs/task1_progress.txt
