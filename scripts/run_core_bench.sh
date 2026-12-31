#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/run_core_bench.sh MODEL_PATH MODEL_NAME [BENCHMARK ...]"
  echo "Benchmarks: CORE_BENCH_LEVEL1 CORE_BENCH_LEVEL2 CORE_BENCH_LEVEL3 CORE_BENCH_LEVEL2_REWRITE CORE_BENCH_LEVEL3_REWRITE"
  exit 1
fi

MODEL_PATH=$1
MODEL_NAME=$2
shift 2

BENCHMARKS=("$@")
if [[ ${#BENCHMARKS[@]} -eq 0 ]]; then
  BENCHMARKS=(
    CORE_BENCH_LEVEL1
    CORE_BENCH_LEVEL2
    CORE_BENCH_LEVEL3
    CORE_BENCH_LEVEL2_REWRITE
    CORE_BENCH_LEVEL3_REWRITE
  )
fi

MODEL_TYPE=${CORE_BENCH_MODEL_TYPE:-qwen3}
if [[ "$MODEL_PATH" == "google/embeddinggemma-2" ]]; then
  MODEL_TYPE=embeddinggemma2
fi
if [[ "$MODEL_TYPE" == embeddinggemma2 ]]; then
  : "${EMBEDDINGGEMMA_PYTHON:?Set EMBEDDINGGEMMA_PYTHON to the inference environment Python}"
  MODEL_ARGS=(--model_type embeddinggemma2 --precision auto --batch_size "${EMBEDDINGGEMMA_BATCH_SIZE:-8}")
else
  export HF_ENDPOINT=${HF_ENDPOINT:-"https://hf-mirror.com"}
  MODEL_ARGS=(
    --model_type qwen3 --precision fp16 --batch_size 16
    --model_kwargs '{"max_length": 8192, "pooler_type": "last", "do_norm": true, "add_eos_id": true, "use_instruction": true, "instruction_template": "Instruct: {task_description}\nQuery: {query}", "instruction_dict_path": "instruction/task_prompts_multilingual.json", "trust_remote_code": true}'
  )
fi
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-"8"}

for BENCHMARK in "${BENCHMARKS[@]}"; do
  TOP_K=50000
  if [[ "$MODEL_TYPE" == embeddinggemma2 && "$BENCHMARK" == CORE_BENCH_LEVEL1 ]]; then
    # L1 has no per-query candidate filtering. Its largest MTEB cutoff is 1,000.
    TOP_K=1000
  fi
  python run_mteb.py \
    --model "${MODEL_PATH}" \
    "${MODEL_ARGS[@]}" \
    --run_kwargs "{\"save_predictions\": true, \"top_k\": ${TOP_K}}" \
    --output_dir "results/${MODEL_NAME}" \
    --benchmark "${BENCHMARK}"
done
