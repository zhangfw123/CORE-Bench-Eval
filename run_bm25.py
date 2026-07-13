"""Run BM25 evaluation on CORE-Bench retrieval benchmarks."""
import json
import sys
import logging
import os

from dataclasses import dataclass, field
from typing import Optional, Any
from transformers import HfArgumentParser
import mteb
from pathlib import Path
from mteb import AbsTaskRetrieval, RetrievalEvaluator
from time import time
from mteb.models.bm25 import bm25_loader, bm25_s

from src import custom_benchmarks as core_benchmarks
from src.custom_benchmarks import *
from src.utils.common import easy_setup_logging

easy_setup_logging()
logger = logging.getLogger(__name__)

CORE_BENCHMARK_NAMES = {
    "CORE_BENCH_LEVEL1",
    "CORE_BENCH_LEVEL2",
    "CORE_BENCH_LEVEL3",
    "CORE_BENCH_LEVEL2_REWRITE",
    "CORE_BENCH_LEVEL3_REWRITE",
}
CORE_TASK_NAMES = set(
    core_benchmarks.CORE_BENCH_LEVEL1_TASKS
    + core_benchmarks.CORE_BENCH_LEVEL2_TASKS
    + core_benchmarks.CORE_BENCH_LEVEL3_TASKS
    + core_benchmarks.CORE_BENCH_LEVEL2_REWRITE_TASKS
    + core_benchmarks.CORE_BENCH_LEVEL3_REWRITE_TASKS
)


def _bm25_safe_call(self, corpus, queries):
    """Patch RetrievalEvaluator.__call__ to clamp top_k to corpus size for BM25."""
    if not self.retriever:
        raise ValueError("Model/Technique has not been provided!")
    if (
        hasattr(self.retriever.model.model, "mteb_model_meta")
        and self.retriever.model.model.mteb_model_meta.name == "bm25s"
    ):
        import bm25s as _bm25s

        safe_top_k = min(self.top_k, len(corpus))

        # Split queries into non-empty and empty (tokenize to nothing under BM25).
        # Empty queries would produce an all-zero score vector and a bm25s warning;
        # we short-circuit them to an empty result dict instead.
        query_ids = list(queries.keys())
        query_texts = [queries[qid] for qid in query_ids]
        tokenized = _bm25s.tokenize(query_texts, stopwords="en")
        non_empty_ids, non_empty_texts, empty_ids = [], [], []
        for qid, ids_row, text in zip(query_ids, tokenized.ids, query_texts):
            if len(ids_row) == 0:
                logger.warning(
                    f"Query {qid!r} tokenizes to empty under BM25 "
                    f"(text={text[:60]!r}…); returning empty result."
                )
                empty_ids.append(qid)
            else:
                non_empty_ids.append(qid)
                non_empty_texts.append(text)

        results = {qid: {} for qid in empty_ids}
        if non_empty_ids:
            non_empty_queries = {qid: queries[qid] for qid in non_empty_ids}
            results.update(
                self.retriever.model.model.search(
                    corpus,
                    non_empty_queries,
                    safe_top_k,
                    score_function="bm25",
                    task_name=self.task_name,
                )
            )
        return results
    else:
        return self.retriever.search(corpus, queries, self.top_k, task_name=self.task_name)

RetrievalEvaluator.__call__ = _bm25_safe_call


def evaluate(
    self,
    model,
    split: str = "test",
    subsets_to_run: list | None = None,
    *,
    encode_kwargs: dict[str, Any] = {},
    **kwargs,
):
    retriever = RetrievalEvaluator(
        retriever=model,
        task_name=self.metadata.name,
        encode_kwargs=encode_kwargs,
        **kwargs,
    )
    scores = {}
    hf_subsets = list(self.hf_subsets) if self.is_multilingual else ["default"]
    if subsets_to_run is not None:
        hf_subsets = [s for s in hf_subsets if s in subsets_to_run]
    for hf_subset in hf_subsets:
        logger.info(f"Subset: {hf_subset}")
        if hf_subset == "default":
            corpus, queries, relevant_docs = (
                self.corpus[split],
                self.queries[split],
                self.relevant_docs[split],
            )
        else:
            corpus, queries, relevant_docs = (
                self.corpus[hf_subset][split],
                self.queries[hf_subset][split],
                self.relevant_docs[hf_subset][split],
            )
        scores[hf_subset] = self._evaluate_subset(
            retriever, corpus, queries, relevant_docs, hf_subset, split=split, **kwargs
        )
    return scores


def _evaluate_subset(
    self, retriever, corpus, queries, relevant_docs, hf_subset: str, **kwargs
):
    start_time = time()
    results = retriever(corpus, queries)
    end_time = time()

    current_split = kwargs.get("split")
    all_filters = getattr(self, "filtered_queries_metadata", {})
    subset_filters = all_filters.get(current_split, {})

    if subset_filters:
        logger.info(f"Applying filtered_corpus_id for subset: {hf_subset}")
        filtered_results = {}
        for qid, doc_scores in results.items():
            if qid in subset_filters:
                allowed_ids = set(map(str, subset_filters[qid]))
                filtered_scores = {
                    doc_id: score
                    for doc_id, score in doc_scores.items()
                    if str(doc_id) in allowed_ids
                }
                filtered_results[qid] = filtered_scores
            else:
                filtered_results[qid] = doc_scores
        results = filtered_results

    save_predictions = kwargs.get("save_predictions", False)
    export_errors = kwargs.get("export_errors", False)
    if save_predictions or export_errors:
        output_folder = Path(kwargs.get("output_folder", "results"))
        if not os.path.isdir(output_folder):
            os.makedirs(output_folder)

    if save_predictions:
        # predictions_dir: flat dir for per-split prediction files (same as other models)
        # falls back to output_folder if not set
        pred_dir = Path(kwargs.get("predictions_dir", str(output_folder)))
        if not os.path.isdir(pred_dir):
            os.makedirs(pred_dir)
        split_key = kwargs.get("split", "test")
        if split_key != "test":
            qrels_save_path = pred_dir / f"{self.metadata.name}_{hf_subset}_{split_key}_predictions.json"
        else:
            qrels_save_path = pred_dir / f"{self.metadata.name}_{hf_subset}_predictions.json"
        with open(qrels_save_path, "w") as f:
            json.dump(results, f)

    try:
        ndcg, _map, recall, precision, naucs = retriever.evaluate(
            relevant_docs, results, retriever.k_values,
            ignore_identical_ids=self.ignore_identical_ids,
        )
    except IndexError as e:
        logger.warning(f"Skipping nAUC calculation due to IndexError: {e}")
        ndcg, _map, recall, precision = retriever.evaluate(
            relevant_docs, results, retriever.k_values,
            ignore_identical_ids=self.ignore_identical_ids,
        )[:4]
        naucs = {}

    try:
        mrr, naucs_mrr = retriever.evaluate_custom(relevant_docs, results, retriever.k_values, "mrr")
    except IndexError as e:
        logger.warning(f"Skipping MRR nAUC calculation due to IndexError: {e}")
        mrr = retriever.evaluate_custom(relevant_docs, results, retriever.k_values, "mrr")[0]
        naucs_mrr = {}

    scores = {
        **{f"ndcg_at_{k.split('@')[1]}": v for (k, v) in ndcg.items()},
        **{f"map_at_{k.split('@')[1]}": v for (k, v) in _map.items()},
        **{f"recall_at_{k.split('@')[1]}": v for (k, v) in recall.items()},
        **{f"precision_at_{k.split('@')[1]}": v for (k, v) in precision.items()},
        **{f"mrr_at_{k.split('@')[1]}": v for (k, v) in mrr.items()},
    }
    self._add_main_score(scores)
    return scores


AbsTaskRetrieval.evaluate = evaluate
AbsTaskRetrieval._evaluate_subset = _evaluate_subset


@dataclass
class EvalArguments:
    output_dir: Optional[str] = field(default="results/bm25", metadata={"help": "output dir for mteb JSON results"})
    predictions_dir: Optional[str] = field(default=None, metadata={"help": "flat dir for prediction files; defaults to output_dir"})
    benchmark: Optional[str] = field(default=None, metadata={"help": "Benchmark name"})
    tasks: Optional[str] = field(default=None, metadata={"help": "',' separated"})

    def __post_init__(self):
        if isinstance(self.tasks, str):
            self.tasks = self.tasks.split(",")
        if self.predictions_dir is None:
            self.predictions_dir = self.output_dir


def main():
    parser = HfArgumentParser(EvalArguments)
    args, *_ = parser.parse_args_into_dataclasses()
    logger.warning(f"Args {args}")

    if args.benchmark:
        if args.benchmark not in CORE_BENCHMARK_NAMES:
            raise ValueError(
                f"Unsupported benchmark: {args.benchmark}. "
                f"Allowed CORE-Bench benchmarks: {sorted(CORE_BENCHMARK_NAMES)}"
            )
        tasks = mteb.get_benchmark(args.benchmark).tasks
    else:
        if not args.tasks:
            raise ValueError("Specify --benchmark or --tasks. This repo only supports CORE-Bench evaluation.")
        unknown = sorted(set(args.tasks or []) - CORE_TASK_NAMES)
        if unknown:
            raise ValueError(
                f"Unsupported task(s): {unknown}. "
                f"This packaged repo only supports CORE-Bench tasks."
            )
        tasks = mteb.get_tasks(tasks=args.tasks)

    logger.warning(f"Selected {len(tasks)} tasks")

    model = bm25_loader(model_name="bm25s")
    # Required for RetrievalEvaluator to dispatch to BM25-specific search path
    model.mteb_model_meta = bm25_s

    os.environ["HF_DATASETS_OFFLINE"] = "0"
    for t in tasks:
        logger.info(f"Running task: {t.metadata.name}")
        evaluation = mteb.MTEB(tasks=[t])
        try:
            os.environ["HF_DATASETS_OFFLINE"] = "1"
            results = evaluation.run(
                model,
                output_folder=args.output_dir,
                top_k=10000,
                save_predictions=True,
                predictions_dir=args.predictions_dir,
            )
        except Exception as e:
            try:
                os.environ["HF_DATASETS_OFFLINE"] = "0"
                results = evaluation.run(
                    model,
                    output_folder=args.output_dir,
                    top_k=10000,
                    save_predictions=True,
                    predictions_dir=args.predictions_dir,
                )
            except Exception as e2:
                logger.error(f"Failed task {t.metadata.name}: {e2}")
                continue

    logger.warning("Done.")


if __name__ == "__main__":
    main()
