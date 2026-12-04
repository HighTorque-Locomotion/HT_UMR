#!/usr/bin/env bash
set -euo pipefail
S=/home/sunteng/HPXLoco_ht/native_full_20261201
W="$S/equal_scaling_20261204"
PY=/home/sunteng/HPXLoco_ht/UMR/.venv/bin/python
R=/home/sunteng/HPXLoco_ht/native_exact_20261201/repo
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_CORETYPE=Haswell
exec taskset -c 0,2,4,6,8,10,12,14 "$PY" "$W/runner/measure_equal_pipelines.py" \
  --work "$W" --native "$S/parallel_build/umr-native" --root "$R" \
  --out "$W/formal_v1" --cases "$W/cases.json" \
  --lock "$S/parallel_execution_20261203/formal_machine.lock" --rounds 3
