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

export HF_ENDPOINT=${HF_ENDPOINT:-"https://hf-mirror.com"}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-"8"}

for BENCHMARK in "${BENCHMARKS[@]}"; do
  python run_mteb.py \
    --model "${MODEL_PATH}" \
    --batch_size 16 \
    --precision fp16 \
    --model_type qwen3 \
    --model_kwargs '{"max_length": 8192, "pooler_type": "last", "do_norm": true, "add_eos_id": true, "use_instruction": true, "instruction_template": "Instruct: {task_description}\nQuery: {query}", "instruction_dict_path": "instruction/task_prompts_multilingual.json", "trust_remote_code": true}' \
    --run_kwargs '{"save_predictions": true, "top_k": 50000}' \
    --output_dir "results/${MODEL_NAME}" \
    --benchmark "${BENCHMARK}"
done
