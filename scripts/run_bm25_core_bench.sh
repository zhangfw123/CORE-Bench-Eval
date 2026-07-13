#!/usr/bin/env bash
set -euo pipefail

export HF_ENDPOINT=${HF_ENDPOINT:-"https://hf-mirror.com"}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-"8"}

OUTPUT_DIR=${1:-"results/bm25"}

BENCHMARKS=(
  CORE_BENCH_LEVEL1
  CORE_BENCH_LEVEL2
  CORE_BENCH_LEVEL3
  CORE_BENCH_LEVEL2_REWRITE
  CORE_BENCH_LEVEL3_REWRITE
)

for BENCHMARK in "${BENCHMARKS[@]}"; do
  python run_bm25.py \
    --benchmark "${BENCHMARK}" \
    --output_dir "${OUTPUT_DIR}" \
    --predictions_dir "${OUTPUT_DIR}"
done
