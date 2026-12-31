from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd

UNI_MTEB_ROOT = Path(__file__).resolve().parents[1]
CORE_BENCH_ROOT = UNI_MTEB_ROOT.parent
DATA_ROOT = Path(os.environ.get("CORE_BENCH_DATA_ROOT", CORE_BENCH_ROOT / "data"))
LEVEL1_ROOT = Path(
    os.environ.get(
        "CORE_BENCH_LEVEL1_ROOT",
        DATA_ROOT / "LEVEL-1",
    )
)

CPRET_SUBSETS = ["C2C", "T2C", "S2Full", "P2Dup"]
CODESEARCHNET_SUBSETS = ["python", "javascript", "go", "ruby", "java", "php"]
CLARC_SUBSETS = [
    "group1_original",
    "group1_asm_long",
    "group1_asm_short",
    "group1_neutral_renamed",
    "group1_wasm",
    "group2_original",
    "group2_asm_long",
    "group2_asm_short",
    "group2_neutral_renamed",
    "group2_wasm",
    "group3_asm_long",
    "group3_helper_as_other_candidates_original",
    "group3_helper_as_other_candidates_neutral_renamed",
    "group3_helper_as_part_of_groundtruth_original",
    "group3_helper_as_part_of_groundtruth_neutral_renamed",
    "group3_helper_as_part_of_groundtruth_wasm",
]
LEVEL1_TASK_TO_SUBSETS = {
    "AppsRetrieval": ["default"],
    "CLARC": CLARC_SUBSETS,
    "COIRCodeSearchNetRetrieval": CODESEARCHNET_SUBSETS,
    "CPRet": CPRET_SUBSETS,
    "CodeFeedbackST": ["default"],
    "CodeSearchNetCCRetrieval": CODESEARCHNET_SUBSETS,
    "CodeSearchNetRetrieval": CODESEARCHNET_SUBSETS,
    "CodeTransOceanContest": ["default"],
    "CodeTransOceanDL": ["default"],
    "CosQA": ["default"],
    "SyntheticText2SQL": ["default"],
}

BENCHMARKS = {
    "CORE_BENCH_LEVEL1": {
        "type": "mteb",
        "tasks": list(LEVEL1_TASK_TO_SUBSETS),
        "task_to_splits": LEVEL1_TASK_TO_SUBSETS,
    },
    "CORE_BENCH_LEVEL2": {
        "type": "jsonl",
        "data_root": DATA_ROOT / "LEVEL-2",
        "tasks": [
            "CORE_L2_SWEBenchProRetrieval",
            "CORE_L2_SWEBenchVerifiedRetrieval",
            "CORE_L2_SWEBenchLiveRetrieval",
            "CORE_L2_SWEBenchPlusPlusRetrieval",
            "CORE_L2_SWEBenchPlusRetrieval",
            "CORE_L2_MultiSWEBenchRetrieval",
            "CORE_L2_SWEBenchMultilingualRetrieval",
        ],
        "task_to_dir": {
            "CORE_L2_SWEBenchProRetrieval": "SWE-bench_Pro",
            "CORE_L2_SWEBenchVerifiedRetrieval": "SWE-bench_Verified",
            "CORE_L2_SWEBenchLiveRetrieval": "SWE-bench-Live",
            "CORE_L2_SWEBenchPlusPlusRetrieval": "SWE-Bench-plus-plus",
            "CORE_L2_SWEBenchPlusRetrieval": "SWE-bench-plus",
            "CORE_L2_MultiSWEBenchRetrieval": "Multi-SWE-bench",
            "CORE_L2_SWEBenchMultilingualRetrieval": "SWE-bench_Multilingual",
        },
    },
    "CORE_BENCH_LEVEL3": {
        "type": "jsonl",
        "data_root": DATA_ROOT / "LEVEL-3",
        "tasks": [
            "CORE_L3_SWEBenchProRetrieval",
            "CORE_L3_SWEBenchVerifiedRetrieval",
            "CORE_L3_MultiSWEBenchRetrieval",
            "CORE_L3_SWEBenchMultilingualRetrieval",
        ],
        "task_to_dir": {
            "CORE_L3_SWEBenchProRetrieval": "SWE-bench_Pro",
            "CORE_L3_SWEBenchVerifiedRetrieval": "SWE-bench_Verified",
            "CORE_L3_MultiSWEBenchRetrieval": "Multi-SWE-bench",
            "CORE_L3_SWEBenchMultilingualRetrieval": "SWE-bench_Multilingual",
        },
    },
    "CORE_BENCH_LEVEL2_REWRITE": {
        "type": "jsonl",
        "data_root": DATA_ROOT / "LEVEL-2",
        "tasks": [
            "CORE_REWRITE_L2_SWEBenchProRetrieval",
            "CORE_REWRITE_L2_SWEBenchVerifiedRetrieval",
            "CORE_REWRITE_L2_SWEBenchLiveRetrieval",
            "CORE_REWRITE_L2_SWEBenchPlusPlusRetrieval",
            "CORE_REWRITE_L2_SWEBenchPlusRetrieval",
            "CORE_REWRITE_L2_MultiSWEBenchRetrieval",
            "CORE_REWRITE_L2_SWEBenchMultilingualRetrieval",
        ],
        "task_to_dir": {
            "CORE_REWRITE_L2_SWEBenchProRetrieval": "SWE-bench_Pro",
            "CORE_REWRITE_L2_SWEBenchVerifiedRetrieval": "SWE-bench_Verified",
            "CORE_REWRITE_L2_SWEBenchLiveRetrieval": "SWE-bench-Live",
            "CORE_REWRITE_L2_SWEBenchPlusPlusRetrieval": "SWE-Bench-plus-plus",
            "CORE_REWRITE_L2_SWEBenchPlusRetrieval": "SWE-bench-plus",
            "CORE_REWRITE_L2_MultiSWEBenchRetrieval": "Multi-SWE-bench",
            "CORE_REWRITE_L2_SWEBenchMultilingualRetrieval": "SWE-bench_Multilingual",
        },
    },
    "CORE_BENCH_LEVEL3_REWRITE": {
        "type": "jsonl",
        "data_root": DATA_ROOT / "LEVEL-3",
        "tasks": [
            "CORE_REWRITE_L3_SWEBenchProRetrieval",
            "CORE_REWRITE_L3_SWEBenchVerifiedRetrieval",
            "CORE_REWRITE_L3_MultiSWEBenchRetrieval",
            "CORE_REWRITE_L3_SWEBenchMultilingualRetrieval",
        ],
        "task_to_dir": {
            "CORE_REWRITE_L3_SWEBenchProRetrieval": "SWE-bench_Pro",
            "CORE_REWRITE_L3_SWEBenchVerifiedRetrieval": "SWE-bench_Verified",
            "CORE_REWRITE_L3_MultiSWEBenchRetrieval": "Multi-SWE-bench",
            "CORE_REWRITE_L3_SWEBenchMultilingualRetrieval": "SWE-bench_Multilingual",
        },
    },
}

KS = [10, 20, 100]
PRIMARY_METRICS = ["ndcg@10", "ndcg@20", "ndcg@100", "recall@10", "recall@100", "hit@10", "acc@10"]


def calculate_metrics(pred_scores: Dict[str, float], gold_set: Set[str]) -> Dict[str, float]:
    if not gold_set:
        return {}
    ranked = sorted(pred_scores, key=lambda doc_id: pred_scores[doc_id], reverse=True)
    results = {"mrr": next((1.0 / (idx + 1) for idx, doc_id in enumerate(ranked) if doc_id in gold_set), 0.0)}
    for k in KS:
        topk = ranked[:k]
        topk_set = set(topk)
        hits = [1 if doc_id in gold_set else 0 for doc_id in topk]
        num_relevant = len(gold_set)
        idcg = sum(1.0 / math.log2(idx + 2) for idx in range(min(num_relevant, k)))
        dcg = sum(hit / math.log2(idx + 2) for idx, hit in enumerate(hits))
        results[f"hit@{k}"] = 1.0 if any(doc_id in gold_set for doc_id in topk) else 0.0
        results[f"acc@{k}"] = 1.0 if gold_set.issubset(topk_set) else 0.0
        results[f"recall@{k}"] = sum(hits) / num_relevant
        results[f"precision@{k}"] = sum(hits) / k
        results[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    return results


def load_qrels_jsonl(qrels_file: Path) -> Dict[str, Set[str]]:
    qrels: Dict[str, Set[str]] = {}
    if not qrels_file.exists():
        return qrels
    with open(qrels_file, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            qrels.setdefault(str(item["query_id"]), set()).add(str(item["corpus_id"]))
    return qrels


_qrels_cache: Dict[tuple[str, str], Optional[Dict[str, Set[str]]]] = {}
_level1_task_cache = {}


def load_mteb_level1_qrels(task_name: str, subset: str) -> Dict[str, Set[str]]:
    if task_name not in _level1_task_cache:
        import mteb

        task = mteb.get_task(task_name)
        task.load_data()
        _level1_task_cache[task_name] = task

    task = _level1_task_cache[task_name]
    if task.is_multilingual:
        relevant_docs = task.relevant_docs[subset]["test"]
    else:
        relevant_docs = task.relevant_docs["test"]

    return {
        str(query_id): {
            str(doc_id)
            for doc_id, score in doc_scores.items()
            if score > 0
        }
        for query_id, doc_scores in relevant_docs.items()
    }


def load_level1_qrels(task_name: str, split: str) -> Optional[Dict[str, Set[str]]]:
    cache_key = (task_name, split)
    if cache_key in _qrels_cache:
        return _qrels_cache[cache_key]

    from datasets import load_from_disk

    qrels: Optional[Dict[str, Set[str]]] = None
    if task_name == "CPRet":
        path = LEVEL1_ROOT / "CPRet" / f"{split}-qrels"
        if path.exists():
            ds = load_from_disk(str(path))
            if hasattr(ds, "keys"):
                ds = ds["test"]
            qrels = {}
            for row in ds:
                if row["score"] > 0:
                    qrels.setdefault(str(row["query-id"]), set()).add(str(row["corpus-id"]))
    elif task_name == "CLARC":
        path = LEVEL1_ROOT / "CLARC" / split
        if path.exists():
            ds = load_from_disk(str(path))
            qrels = {}
            for row in ds:
                if row["relevance"] > 0:
                    qrels.setdefault(str(row["query_id"]), set()).add(str(row["code_id"]))
    elif task_name in LEVEL1_TASK_TO_SUBSETS:
        qrels = load_mteb_level1_qrels(task_name, split)

    _qrels_cache[cache_key] = qrels
    return qrels


def prediction_candidates(model_dir: Path, task_name: str, split: str) -> list[Path]:
    return [
        model_dir / f"{task_name}_{split}_predictions.json",
        model_dir / f"{task_name}_{split}_test_predictions.json",
    ]


def collect_mteb_task(model_name: str, model_dir: Path, benchmark_name: str, task_name: str, splits: List[str]) -> Optional[List[dict]]:
    split_files = {}
    for split in splits:
        pred_file = next((path for path in prediction_candidates(model_dir, task_name, split) if path.exists()), None)
        if pred_file is None:
            return None
        split_files[split] = pred_file

    rows = []
    for split, pred_file in split_files.items():
        qrels = load_level1_qrels(task_name, split)
        if qrels is None:
            return None
        with open(pred_file, encoding="utf-8") as f:
            predictions = json.load(f)
        for query_id, pred_scores in predictions.items():
            metrics = calculate_metrics(pred_scores, qrels.get(str(query_id), set()))
            if metrics:
                metrics.update({"model": model_name, "benchmark": benchmark_name, "task": task_name, "split": split, "query_id": query_id})
                rows.append(metrics)
    return rows or None


def collect_jsonl_task(model_name: str, model_dir: Path, benchmark_name: str, task_name: str, data_root: Path, dir_name: str) -> Optional[List[dict]]:
    data_dir = data_root / dir_name
    if not data_dir.is_dir():
        return None
    repos = sorted(path.name for path in data_dir.iterdir() if path.is_dir())
    split_files = {}
    for repo in repos:
        split = f"test_{repo}"
        candidates = prediction_candidates(model_dir, task_name, split)
        # run_mteb.py and run_bm25.py include the default HF subset in repository filenames.
        candidates.append(model_dir / f"{task_name}_default_{split}_predictions.json")
        pred_file = next((path for path in candidates if path.exists()), None)
        if pred_file is None:
            return None
        split_files[repo] = pred_file

    rows = []
    for repo, pred_file in split_files.items():
        qrels = load_qrels_jsonl(data_dir / repo / "qrels.jsonl")
        with open(pred_file, encoding="utf-8") as f:
            predictions = json.load(f)
        for query_id, pred_scores in predictions.items():
            metrics = calculate_metrics(pred_scores, qrels.get(str(query_id), set()))
            if metrics:
                metrics.update({"model": model_name, "benchmark": benchmark_name, "task": task_name, "split": repo, "query_id": query_id})
                rows.append(metrics)
    return rows or None


def collect_model_data(model_name: str, model_dir: Path, benchmark_names: List[str]) -> pd.DataFrame:
    all_rows = []
    for benchmark_name in benchmark_names:
        cfg = BENCHMARKS[benchmark_name]
        for task_name in cfg["tasks"]:
            if cfg["type"] == "mteb":
                rows = collect_mteb_task(model_name, model_dir, benchmark_name, task_name, cfg["task_to_splits"][task_name])
            else:
                rows = collect_jsonl_task(
                    model_name,
                    model_dir,
                    benchmark_name,
                    task_name,
                    cfg["data_root"],
                    cfg["task_to_dir"][task_name],
                )
            if rows:
                all_rows.extend(rows)
    return pd.DataFrame(all_rows)


def build_overall_table(df: pd.DataFrame, models: List[str], benchmark_names: List[str]) -> pd.DataFrame:
    records = []
    for benchmark_name in benchmark_names:
        for model in models:
            sub = df[(df["benchmark"] == benchmark_name) & (df["model"] == model)]
            row = {"Benchmark": benchmark_name, "Model": model, "Queries": int(sub["query_id"].nunique()) if not sub.empty else 0}
            for metric in PRIMARY_METRICS:
                row[metric] = sub[metric].mean() if not sub.empty else float("nan")
            records.append(row)
    return pd.DataFrame(records)


def build_task_table(df: pd.DataFrame, benchmark_name: str, models: List[str]) -> pd.DataFrame:
    records = []
    for task in BENCHMARKS[benchmark_name]["tasks"]:
        tdf = df[(df["benchmark"] == benchmark_name) & (df["task"] == task)]
        for model in models:
            mdf = tdf[tdf["model"] == model]
            row = {"Benchmark": benchmark_name, "Task": task, "Model": model, "Queries": int(mdf["query_id"].nunique()) if not mdf.empty else 0}
            for metric in PRIMARY_METRICS:
                row[metric] = mdf[metric].mean() if not mdf.empty else float("nan")
            records.append(row)
    return pd.DataFrame(records)


def export_to_excel(df: pd.DataFrame, output_file: Path, benchmark_names: List[str], models: List[str]) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        build_overall_table(df, models, benchmark_names).to_excel(writer, sheet_name="Overall", index=False)
        task_tables = [build_task_table(df, benchmark_name, models) for benchmark_name in benchmark_names]
        pd.concat(task_tables, ignore_index=True).to_excel(writer, sheet_name="ByTask", index=False)
        df.to_excel(writer, sheet_name="PerQuery", index=False)


def parse_args():
    parser = argparse.ArgumentParser(description="Collect CORE-Bench prediction JSON files into an Excel report.")
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument("--model_dirs", nargs="+", help="Result directories, one per model")
    model_group.add_argument("--results_root", help="Root containing per-model result directories")
    parser.add_argument("--models", nargs="+", help="Model names under --results_root")
    parser.add_argument("--postfix", default="", help="Optional suffix appended to model directory names")
    parser.add_argument("--output_file", default="core_bench_results.xlsx")
    parser.add_argument("--benchmarks", nargs="+", choices=list(BENCHMARKS), default=list(BENCHMARKS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.model_dirs:
        model_dirs = {Path(path).name: Path(path) for path in args.model_dirs}
    else:
        if not args.models:
            print("Error: --models is required with --results_root", file=sys.stderr)
            sys.exit(1)
        root = Path(args.results_root)
        model_dirs = {
            model: root / f"{model}-{args.postfix}" if args.postfix else root / model
            for model in args.models
        }

    model_dirs = {name: path for name, path in model_dirs.items() if path.is_dir()}
    if not model_dirs:
        print("Error: no valid model directories", file=sys.stderr)
        sys.exit(1)

    all_dfs = []
    for model_name, model_dir in model_dirs.items():
        df = collect_model_data(model_name, model_dir, args.benchmarks)
        if df.empty:
            print(f"[Warning] no complete CORE-Bench tasks found for {model_name}")
            continue
        print(f"{model_name}: collected {len(df)} per-query rows")
        all_dfs.append(df)

    if not all_dfs:
        print("Error: no results collected", file=sys.stderr)
        sys.exit(1)

    combined = pd.concat(all_dfs, ignore_index=True)
    output_file = Path(args.output_file)
    export_to_excel(combined, output_file, args.benchmarks, sorted(model_dirs))
    print(f"Saved: {output_file}")


if __name__ == "__main__":
    main()
