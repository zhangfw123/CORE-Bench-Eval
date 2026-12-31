from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd
from openpyxl import Workbook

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

LEVEL1 = "CORE_BENCH_LEVEL1"
LEVEL2 = "CORE_BENCH_LEVEL2"
LEVEL3 = "CORE_BENCH_LEVEL3"
AVERAGES = {
    "Original": [LEVEL1, LEVEL2, LEVEL3],
    "Rewritten": [LEVEL2 + "_REWRITE", LEVEL3 + "_REWRITE"],
}
BOARD_METRICS = ["ndcg@10", "recall@100"]
KS = [10, 20, 100]
PRIMARY_METRICS = ["ndcg@10", "ndcg@20", "ndcg@100", "recall@10", "recall@100", "hit@10", "acc@10"]


def calculate_metrics(pred_scores: Dict[str, float], gold_set: Set[str]) -> Dict[str, float]:
    if not gold_set:
        return {}
    # Repository ties keep the prediction order, as in the paper collector.
    ranked = sorted(pred_scores, key=pred_scores.get, reverse=True)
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


GradedQrels = Dict[str, Dict[str, int]]
_qrels_cache: Dict[tuple[str, str], Optional[GradedQrels]] = {}
_level1_task_cache = {}


def load_mteb_level1_qrels(task_name: str, subset: str) -> GradedQrels:
    if task_name not in _level1_task_cache:
        import mteb

        task = mteb.get_task(task_name)
        task.load_data()
        # Keep only judgments across subsets.
        _level1_task_cache[task_name] = task.relevant_docs

    splits = _level1_task_cache[task_name]
    relevant_docs = splits["test"] if subset == "default" else splits[subset]["test"]

    return {
        str(query_id): {str(doc_id): int(score) for doc_id, score in doc_scores.items() if score > 0}
        for query_id, doc_scores in relevant_docs.items()
        if any(score > 0 for score in doc_scores.values())
    }


def load_level1_qrels(task_name: str, split: str) -> Optional[GradedQrels]:
    cache_key = (task_name, split)
    if cache_key in _qrels_cache:
        return _qrels_cache[cache_key]

    from datasets import load_from_disk

    qrels: Optional[GradedQrels] = None
    if task_name == "CPRet":
        path = LEVEL1_ROOT / "CPRet" / f"{split}-qrels"
        if path.exists():
            ds = load_from_disk(str(path))
            if hasattr(ds, "keys"):
                ds = ds["test"]
            qrels = {}
            for row in ds:
                if row["score"] > 0:
                    qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])
    elif task_name == "CLARC":
        path = LEVEL1_ROOT / "CLARC" / split
        if path.exists():
            ds = load_from_disk(str(path))
            qrels = {}
            for row in ds:
                if row["relevance"] > 0:
                    qrels.setdefault(str(row["query_id"]), {})[str(row["code_id"])] = int(row["relevance"])
    elif task_name in LEVEL1_TASK_TO_SUBSETS:
        qrels = load_mteb_level1_qrels(task_name, split)

    _qrels_cache[cache_key] = qrels
    return qrels


def prediction_candidates(model_dir: Path, task_name: str, split: str) -> list[Path]:
    return [
        model_dir / f"{task_name}_{split}_predictions.json",
        model_dir / f"{task_name}_{split}_test_predictions.json",
    ]


def read_mteb_subsets(model_dir: Path, task: str, splits: List[str]) -> list[dict]:
    """Use the same scores.test entries as the paper, including the BM25 layout."""
    paths = list(model_dir.glob(f"*/*/{task}.json"))
    if not paths:
        return []
    if len(paths) > 1:
        raise ValueError(f"Multiple MTEB results for {task} in {model_dir}. Use one revision per directory.")
    path = paths[0]
    result = json.loads(path.read_text(encoding="utf-8"))
    entries = result["scores"]["test"]
    if result.get("task_name", task) != task:
        raise ValueError(f"Unexpected MTEB task in {path}")
    rows = []
    for entry in entries:
        split = entry.get("hf_subset", "default")
        row = {"Split": split, "Source": "MTEB"}
        for metric in PRIMARY_METRICS:
            value = entry.get(metric.replace("@", "_at_"))
            if value is not None:
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"Invalid {metric} for {split} in {path}")
                row[metric] = value
            elif metric in BOARD_METRICS:
                raise ValueError(f"Missing {metric} for {split} in {path}")
        rows.append(row)
    if sorted(row["Split"] for row in rows) != sorted(splits):
        raise ValueError(f"Expected one test score for every {task} subset in {path}")
    return rows


def check_coverage(predictions, qrels, path):
    missing = qrels.keys() - predictions.keys()
    if missing or not qrels:
        raise ValueError(f"{path}: {len(qrels)} labeled queries, {len(missing)} missing predictions")


def score_level1(predictions, qrels: GradedQrels):
    # MTEB 1.38.9 RetrievalEvaluator.evaluate uses graded TREC NDCG and TREC ties.
    import pytrec_eval

    cutoffs = ",".join(map(str, KS))
    measures = {f"ndcg_cut.{cutoffs}", f"recall.{cutoffs}", f"P.{cutoffs}", "recip_rank"}
    scores = pytrec_eval.RelevanceEvaluator(qrels, measures).evaluate(predictions)
    for uid in qrels:
        values = scores[uid]
        metrics = {"mrr": values["recip_rank"]}
        for k in KS:
            recall = values[f"recall_{k}"]
            metrics[f"ndcg@{k}"] = values[f"ndcg_cut_{k}"]
            metrics[f"recall@{k}"] = recall
            metrics[f"precision@{k}"] = values[f"P_{k}"]
            metrics[f"hit@{k}"] = float(recall > 0)
            metrics[f"acc@{k}"] = float(recall == 1)
        yield uid, metrics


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
            raise FileNotFoundError(f"Missing L1 judgments for {task_name}/{split} under {LEVEL1_ROOT}")
        with open(pred_file, encoding="utf-8") as f:
            predictions = json.load(f)
        check_coverage(predictions, qrels, pred_file)
        for query_id, metrics in score_level1(predictions, qrels):
            metrics.update(model=model_name, benchmark=benchmark_name, task=task_name, split=split, query_id=query_id)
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
        check_coverage(predictions, qrels, pred_file)
        for query_id, pred_scores in predictions.items():
            metrics = calculate_metrics(pred_scores, qrels.get(str(query_id), set()))
            if metrics:
                metrics.update({"model": model_name, "benchmark": benchmark_name, "task": task_name, "split": repo, "query_id": query_id})
                rows.append(metrics)
    return rows or None


def collect_model_data(model_name: str, model_dir: Path, benchmark_names: List[str], *, rescore_l1=False):
    query_rows, native = [], []
    for benchmark_name in benchmark_names:
        cfg = BENCHMARKS[benchmark_name]
        for task_name in cfg["tasks"]:
            if cfg["type"] == "mteb":
                splits = cfg["task_to_splits"][task_name]
                if not rescore_l1:
                    scores = read_mteb_subsets(model_dir, task_name, splits)
                    if scores:
                        for score in scores:
                            score.update(Model=model_name, Benchmark=benchmark_name, Task=task_name)
                        native.extend(scores)
                        continue
                rows = collect_mteb_task(model_name, model_dir, benchmark_name, task_name, splits)
            else:
                rows = collect_jsonl_task(
                    model_name, model_dir, benchmark_name, task_name,
                    cfg["data_root"], cfg["task_to_dir"][task_name],
                )
            if rows:
                query_rows.extend(rows)
    return pd.DataFrame(query_rows), native


def build_subset_table(df: pd.DataFrame, native: list[dict]) -> pd.DataFrame:
    records = list(native)
    if not df.empty:
        keys = ["benchmark", "model", "task", "split"]
        for (level, model, task, split), group in df.groupby(keys, sort=False):
            # MTEB rounds each subset score before it is written to the task JSON.
            if level == LEVEL1:
                metrics = {m: round(sum(group[m]) / len(group), 5) for m in PRIMARY_METRICS}
            else:
                metrics = group[PRIMARY_METRICS].mean().to_dict()
            records.append({
                "Benchmark": level, "Model": model, "Task": task, "Split": split,
                "Source": "Predictions", "Queries": len(group), **metrics,
            })
    columns = ["Benchmark", "Model", "Task", "Split", "Source", "Queries", *PRIMARY_METRICS]
    return pd.DataFrame(records, columns=columns)


def macro_average(group: pd.DataFrame) -> dict:
    # Native task JSONs do not carry query counts. Never report a partial count.
    queries = group["Queries"]
    return {
        "Queries": int(queries.sum()) if queries.notna().all() else None,
        **group[PRIMARY_METRICS].mean(skipna=False).to_dict(),
    }


def build_task_table(subsets: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (level, model, task), group in subsets.groupby(["Benchmark", "Model", "Task"], sort=False):
        records.append({
            "Benchmark": level, "Task": task, "Model": model, "Subsets": len(group), **macro_average(group),
        })
    return pd.DataFrame(records)


def build_overall_table(tasks: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (level, model), group in tasks.groupby(["Benchmark", "Model"], sort=False):
        expected = BENCHMARKS[level]["tasks"]
        complete = set(group["Task"]) == set(expected)
        if not complete:
            missing = sorted(set(expected) - set(group["Task"]))
            print(f"[Warning] {model} {level} missing {missing}. Only reporting completed tasks.")
        records.append({
            "Benchmark": level, "Model": model, "Tasks": f"{len(group)}/{len(expected)}",
            "Complete": complete, **macro_average(group),
        })
    return pd.DataFrame(records)


def build_leaderboard(overall: pd.DataFrame) -> pd.DataFrame:
    records = []
    for model, group in overall[overall["Complete"]].groupby("Model", sort=False):
        scores = group.set_index("Benchmark")[BOARD_METRICS]
        for name, levels in AVERAGES.items():
            if all(level in scores.index for level in levels):
                scores.loc[name] = scores.loc[levels].mean()
        for level, row in scores.iterrows():
            records.append({"Model": model, "Group": level, **(row * 100).to_dict()})
    return pd.DataFrame(records, columns=["Model", "Group", *BOARD_METRICS])


def export_to_excel(df: pd.DataFrame, output_file: Path, native: list[dict]) -> None:
    subsets = build_subset_table(df, native)
    tasks = build_task_table(subsets)
    overall = build_overall_table(tasks)
    leaderboard = build_leaderboard(overall)
    print(leaderboard.to_string(index=False, float_format="{:.1f}".format))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    # Stream large L1 exports and keep Excel's row limit for multi-model runs.
    workbook = Workbook(write_only=True)
    tables = {"Overall": overall, "ByTask": tasks, "BySubset": subsets, "Leaderboard": leaderboard}
    if not df.empty:
        tables["PerQuery"] = df
    for name, table in tables.items():
        sheet = workbook.create_sheet(name)
        sheet.append(list(table.columns))
        for i, values in enumerate(table.itertuples(index=False, name=None)):
            if i and i % 1_048_575 == 0:
                sheet = workbook.create_sheet(f"{name}_{i // 1_048_575 + 1}")
                sheet.append(list(table.columns))
            sheet.append(values)
    workbook.save(output_file)


def parse_args():
    parser = argparse.ArgumentParser(description="Collect CORE-Bench prediction JSON files into an Excel report.")
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument("--model_dirs", nargs="+", help="Result directories, one per model")
    model_group.add_argument("--results_root", help="Root containing per-model result directories")
    parser.add_argument("--models", nargs="+", help="Model names under --results_root")
    parser.add_argument("--postfix", default="", help="Optional suffix appended to model directory names")
    parser.add_argument("--output_file", default="core_bench_results.xlsx")
    parser.add_argument("--benchmarks", nargs="+", choices=list(BENCHMARKS), default=list(BENCHMARKS))
    parser.add_argument("--rescore_l1", action="store_true", help="Use flat L1 predictions even when MTEB scores exist")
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
    native = []
    for model_name, model_dir in model_dirs.items():
        df, subsets = collect_model_data(model_name, model_dir, args.benchmarks, rescore_l1=args.rescore_l1)
        if df.empty and not subsets:
            print(f"[Warning] no complete CORE-Bench tasks found for {model_name}")
            continue
        print(f"{model_name}: {len(df)} per-query rows, {len(subsets)} MTEB subset scores")
        native.extend(subsets)
        if not df.empty:
            all_dfs.append(df)

    if not all_dfs and not native:
        print("Error: no results collected", file=sys.stderr)
        sys.exit(1)

    combined = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
    output_file = Path(args.output_file)
    export_to_excel(combined, output_file, native)
    print(f"Saved: {output_file}")


if __name__ == "__main__":
    main()
