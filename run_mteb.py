from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from time import time
from typing import Any, Optional

import mteb
import torch
from mteb import AbsTaskRetrieval, RetrievalEvaluator
from mteb.models.sentence_transformer_wrapper import SentenceTransformerWrapper
from transformers import HfArgumentParser

from src import custom_benchmarks as core_benchmarks
from src.custom_benchmarks import *  # noqa: F403 - registers CORE-Bench tasks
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


def evaluate(
    self,
    model,
    split: str = "test",
    subsets_to_run: list | None = None,
    *,
    encode_kwargs: dict[str, Any] | None = None,
    **kwargs,
):
    retriever = RetrievalEvaluator(
        retriever=model,
        task_name=self.metadata.name,
        encode_kwargs=encode_kwargs or {},
        **kwargs,
    )
    scores = {}
    hf_subsets = list(self.hf_subsets) if self.is_multilingual else ["default"]
    if subsets_to_run is not None:
        hf_subsets = [subset for subset in hf_subsets if subset in subsets_to_run]

    for hf_subset in hf_subsets:
        logger.info("Subset: %s", hf_subset)
        if hf_subset == "default":
            corpus = self.corpus[split]
            queries = self.queries[split]
            relevant_docs = self.relevant_docs[split]
        else:
            corpus = self.corpus[hf_subset][split]
            queries = self.queries[hf_subset][split]
            relevant_docs = self.relevant_docs[hf_subset][split]

        if hasattr(model, "prepare_core_corpus"):
            corpus = model.prepare_core_corpus(corpus)
        scores[hf_subset] = self._evaluate_subset(
            retriever,
            corpus,
            queries,
            relevant_docs,
            hf_subset,
            split=split,
            **kwargs,
        )
    return scores


def _evaluate_subset(self, retriever, corpus, queries, relevant_docs, hf_subset: str, **kwargs):
    start_time = time()
    results = retriever(corpus, queries)
    logger.info("Retrieval finished in %.2fs", time() - start_time)

    split = kwargs.get("split", "test")
    subset_filters = getattr(self, "filtered_queries_metadata", {}).get(split, {})
    if subset_filters:
        filtered_results = {}
        for qid, doc_scores in results.items():
            if qid in subset_filters:
                allowed_ids = set(map(str, subset_filters[qid]))
                filtered_results[qid] = {
                    doc_id: score
                    for doc_id, score in doc_scores.items()
                    if str(doc_id) in allowed_ids
                }
            else:
                filtered_results[qid] = doc_scores
        results = filtered_results

    output_folder = Path(kwargs.get("output_folder", "results"))
    save_predictions = kwargs.get("save_predictions", False)
    export_errors = kwargs.get("export_errors", False)
    if save_predictions or export_errors:
        output_folder.mkdir(parents=True, exist_ok=True)

    if save_predictions:
        top_k = kwargs.get("top_k")
        if top_k is not None:
            for qid, doc_scores in list(results.items()):
                keep = set(
                    sorted(doc_scores, key=lambda doc_id: doc_scores[doc_id], reverse=True)[:top_k]
                )
                results[qid] = {doc_id: score for doc_id, score in doc_scores.items() if doc_id in keep}

        if split != "test":
            predictions_path = output_folder / f"{self.metadata.name}_{hf_subset}_{split}_predictions.json"
        else:
            predictions_path = output_folder / f"{self.metadata.name}_{hf_subset}_predictions.json"
        with open(predictions_path, "w", encoding="utf-8") as f:
            json.dump(results, f)

    try:
        ndcg, _map, recall, precision, naucs = retriever.evaluate(
            relevant_docs,
            results,
            retriever.k_values,
            ignore_identical_ids=self.ignore_identical_ids,
        )
    except IndexError as exc:
        logger.warning("Skipping nAUC calculation due to IndexError: %s", exc)
        ndcg, _map, recall, precision = retriever.evaluate(
            relevant_docs,
            results,
            retriever.k_values,
            ignore_identical_ids=self.ignore_identical_ids,
        )[:4]
        naucs = {}

    try:
        mrr, naucs_mrr = retriever.evaluate_custom(
            relevant_docs,
            results,
            retriever.k_values,
            "mrr",
        )
    except IndexError as exc:
        logger.warning("Skipping MRR nAUC calculation due to IndexError: %s", exc)
        mrr = retriever.evaluate_custom(relevant_docs, results, retriever.k_values, "mrr")[0]
        naucs_mrr = {}

    scores = {
        **{f"ndcg_at_{k.split('@')[1]}": v for k, v in ndcg.items()},
        **{f"map_at_{k.split('@')[1]}": v for k, v in _map.items()},
        **{f"recall_at_{k.split('@')[1]}": v for k, v in recall.items()},
        **{f"precision_at_{k.split('@')[1]}": v for k, v in precision.items()},
        **{f"mrr_at_{k.split('@')[1]}": v for k, v in mrr.items()},
    }
    self._add_main_score(scores)

    if export_errors:
        top_k = kwargs.get("top_k", 1)
        errors = {}
        for qid, doc_scores in results.items():
            top_docs = sorted(doc_scores, key=lambda doc_id: doc_scores[doc_id], reverse=True)[:top_k]
            expected_docs = set(relevant_docs.get(qid, {}))
            false_positives = [doc_id for doc_id in top_docs if doc_id not in expected_docs]
            false_negatives = [doc_id for doc_id in expected_docs if doc_id not in top_docs]
            if false_positives or false_negatives:
                errors[qid] = {
                    "false_positives": false_positives,
                    "false_negatives": false_negatives,
                }

        if split != "test":
            errors_path = output_folder / f"{self.metadata.name}_{hf_subset}_{split}_errors.json"
        else:
            errors_path = output_folder / f"{self.metadata.name}_{hf_subset}_errors.json"
        with open(errors_path, "w", encoding="utf-8") as f:
            json.dump(errors, f)

    return scores


AbsTaskRetrieval.evaluate = evaluate
AbsTaskRetrieval._evaluate_subset = _evaluate_subset


@dataclass
class EvalArguments:
    model: Optional[str] = field(
        default=None,
        metadata={"help": "Path to pretrained model or Hugging Face model id"},
    )
    model_kwargs: Optional[str] = field(
        default=None,
        metadata={"help": "JSON kwargs for the model loader"},
    )
    mteb_model: bool = field(
        default=False,
        metadata={"help": "Use MTEB native sentence-transformer loader"},
    )
    model_type: Optional[str] = field(
        default=None,
        metadata={"help": "Dense model backend, e.g. qwen3 or embeddinggemma2"},
    )
    encode_kwargs: Optional[str] = field(
        default=None,
        metadata={"help": "JSON kwargs passed to model.encode"},
    )
    run_kwargs: Optional[str] = field(
        default=None,
        metadata={"help": "JSON kwargs passed to MTEB.run"},
    )
    output_dir: str = field(default="results", metadata={"help": "Output directory"})
    benchmark: Optional[str] = field(default=None, metadata={"help": "CORE-Bench benchmark name"})
    tasks: Optional[str] = field(default=None, metadata={"help": "Comma-separated CORE task names"})
    only_load: bool = field(default=False, metadata={"help": "Only load selected task data"})
    load_model: bool = field(default=False, metadata={"help": "Load model when --only_load is set"})
    batch_size: Optional[int] = field(default=None, metadata={"help": "Batch size for encode_kwargs"})
    precision: Optional[str] = field(default=None, metadata={"help": "fp16, bf16, fp32, amp_fp16, amp_bf16 or auto for EmbeddingGemma 2"})

    def __post_init__(self):
        if self.model_type is None:
            self.model_type = "embeddinggemma2" if self.model == "google/embeddinggemma-2" else "qwen3"
        gemma = self.model_type == "embeddinggemma2"
        if self.batch_size is None:
            self.batch_size = 8 if gemma else 128
        if self.precision is None:
            self.precision = "auto" if gemma else "fp16"
        if isinstance(self.tasks, str):
            self.tasks = [task for task in self.tasks.split(",") if task]
        for field_name in ("model_kwargs", "encode_kwargs", "run_kwargs"):
            value = getattr(self, field_name)
            if value is None:
                setattr(self, field_name, {})
            elif isinstance(value, str):
                setattr(self, field_name, json.loads(value))


def select_tasks(args: EvalArguments):
    if args.benchmark:
        if args.benchmark not in CORE_BENCHMARK_NAMES:
            raise ValueError(
                f"Unsupported benchmark: {args.benchmark}. "
                f"Allowed CORE-Bench benchmarks: {sorted(CORE_BENCHMARK_NAMES)}"
            )
        return mteb.get_benchmark(args.benchmark).tasks

    if args.tasks:
        unknown = sorted(set(args.tasks) - CORE_TASK_NAMES)
        if unknown:
            raise ValueError(
                f"Unsupported task(s): {unknown}. "
                f"This packaged repo only registers CORE-Bench tasks."
            )
        return mteb.get_tasks(tasks=args.tasks)

    raise ValueError("Specify --benchmark or --tasks. This repo only supports CORE-Bench evaluation.")


def get_model(
    model_name: str,
    model_type: str | None = None,
    in_mteb: bool = False,
    precision: str | None = None,
    **kwargs,
):
    if model_type == "embeddinggemma2" or (model_type is None and model_name == "google/embeddinggemma-2"):
        if in_mteb:
            raise ValueError("Remove --mteb_model to use the EmbeddingGemma 2 code prompts")
        from src.models.embeddinggemma2 import EmbeddingGemma2

        return EmbeddingGemma2(model_name, precision=precision or "auto", **kwargs)

    model_type = model_type or "qwen3"
    precision = precision or "fp16"
    if in_mteb:
        from mteb.model_meta import sentence_transformers_loader

        model = sentence_transformers_loader(model_name=model_name, revision=None)
        if isinstance(model, SentenceTransformerWrapper):
            from src.models import mteb_sentence_transformer_patch as mstp

            model.encode = partial(mstp.encode, self=model)
            model.start = partial(mstp.start, self=model)
            model.stop = partial(mstp.stop, self=model)
            if precision == "fp16":
                model.model.half()
            elif precision == "amp_fp16":
                mstp.AMP_DTYPE = torch.float16
            elif precision == "amp_bf16":
                mstp.AMP_DTYPE = torch.bfloat16
        return model

    from src.models.my_mteb_emb_model import MyMtebModel

    return MyMtebModel(model_name, model_type=model_type, precision=precision, **kwargs)


def run_eval(model, tasks: list, args: EvalArguments):
    if not tasks:
        raise RuntimeError("No task selected")

    encode_kwargs = dict(args.encode_kwargs)
    encode_kwargs["batch_size"] = args.batch_size
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    started = False
    if (args.model_type == "embeddinggemma2" or torch.cuda.device_count() > 1) and hasattr(model, "start"):
        model.start()
        started = True

    try:
        for task in tasks:
            task._eval_subsets_to_load = args.run_kwargs.get("eval_subsets")
            logger.info("Running CORE-Bench task: %s", task.metadata.name)
            evaluation = mteb.MTEB(tasks=[task])
            evaluation.run(
                model,
                output_folder=args.output_dir,
                encode_kwargs=encode_kwargs,
                **args.run_kwargs,
            )
    finally:
        if started and hasattr(model, "stop"):
            model.stop()


def main():
    parser = HfArgumentParser(EvalArguments)
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        with open(os.path.abspath(sys.argv[1]), encoding="utf-8") as f:
            config = json.load(f)
        logger.info("JSON config %s:\n%s", f.name, json.dumps(config, indent=2))
        args, *_ = parser.parse_dict(config)
    else:
        args, *_ = parser.parse_args_into_dataclasses()
        logger.info("Args: %s", args)

    tasks = select_tasks(args)
    logger.info("Selected %d task(s):\n%s", len(tasks), "\n".join(str(task) for task in tasks))

    if args.only_load:
        for task in tasks:
            task._eval_subsets_to_load = args.run_kwargs.get("eval_subsets")
            logger.info("Loading task data: %s", task.metadata.name)
            task.load_data()
        if not args.load_model:
            return

    if not args.model:
        raise ValueError("--model is required unless --only_load is used without --load_model")

    model = get_model(
        args.model,
        model_type=args.model_type,
        in_mteb=args.mteb_model,
        precision=args.precision,
        **args.model_kwargs,
    )
    if args.only_load:
        if args.model_type == "embeddinggemma2":
            model.start()
            model.stop()
        return

    run_eval(model, tasks, args)
    logger.info("Done %d task(s).", len(tasks))


if __name__ == "__main__":
    main()
