import mteb
import os
from mteb.tasks.Retrieval.multilingual.MLQARetrieval import MLQARetrieval as MLQARetrieval_old
from mteb.abstasks.AbsTaskRetrieval import AbsTaskRetrieval
from mteb.abstasks.MultilingualTask import MultilingualTask
import json
import datasets
import csv
from mteb.abstasks.TaskMetadata import TaskMetadata
from mteb.benchmarks.benchmark import Benchmark
from mteb.overview import MTEBTasks, get_task, get_tasks

# Register the new tasks
from mteb.overview import TASKS_REGISTRY


_SUBSETS = [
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
    "group3_helper_as_part_of_groundtruth_wasm"
]
_LEVEL1_ROOT = os.environ.get("CORE_BENCH_LEVEL1_ROOT")
_DATASET_PATH = os.path.join(_LEVEL1_ROOT, "CLARC") if _LEVEL1_ROOT else "CLARC"

class CLARC(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CLARC",
        description="CLARC dataset for code retrieval evaluation across multiple groups and settings",
        reference="https://huggingface.co/datasets/ClarcTeam/CLARC",
        dataset={
            "path": _DATASET_PATH,
            "revision": "main",
        },
        type="Retrieval",
        category="s2p",
        modalities=["text"],
        eval_splits=["test"],

        eval_langs={subset: ["eng-Latn"] for subset in _SUBSETS},
        main_score="ndcg_at_10",
        date=("2024-01-01", "2024-12-31"),
        domains=["Programming"],
        task_subtypes=["Code retrieval"],
        license="apache-2.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        prompt={"query": "Retrieve the most relevant code snippet for the given query."},
    )
    @property
    def is_multilingual(self):
        return True
    def load_data(self, **kwargs) -> None:
        if self.data_loaded:
            return

        dataset_path = self.metadata.dataset['path']

        self.queries = {}
        self.corpus = {}
        self.relevant_docs = {}

        selected_subsets = getattr(self, "_eval_subsets_to_load", None)
        subsets = selected_subsets or _SUBSETS
        unknown_subsets = sorted(set(subsets) - set(_SUBSETS))
        if unknown_subsets:
            raise ValueError(f"Unknown CLARC subset(s): {unknown_subsets}")

        for subset_name in subsets:

            self.queries[subset_name] = {'test': {}}
            self.corpus[subset_name] = {'test': {}}
            self.relevant_docs[subset_name] = {'test': {}}

            full_path = os.path.join(dataset_path, subset_name)


            dataset_data = datasets.load_from_disk(full_path)

            for item in dataset_data:
                query_id = str(item['query_id'])
                code_id = str(item['code_id'])
                query_text = item['query_text']
                code_text = item['code_text']
                relevance = item['relevance']


                if query_id not in self.queries[subset_name]['test']:
                    self.queries[subset_name]['test'][query_id] = query_text


                if code_id not in self.corpus[subset_name]['test']:
                    self.corpus[subset_name]['test'][code_id] = {"text": code_text}


                if relevance > 0:
                    if query_id not in self.relevant_docs[subset_name]['test']:
                        self.relevant_docs[subset_name]['test'][query_id] = {}
                    self.relevant_docs[subset_name]['test'][query_id][code_id] = relevance

            # 过滤没有金标准的 Query
            invalid_queries = []
            current_queries = self.queries[subset_name]['test']
            current_qrels = self.relevant_docs[subset_name]['test']

            for qid in current_queries:
                if qid not in current_qrels or len(current_qrels[qid]) == 0:
                    invalid_queries.append(qid)

            # 从当前子集的 queries 字典中移除无效项
            for qid in invalid_queries:
                current_queries.pop(qid)

            if invalid_queries:
                print(f"[CLARC] Subset '{subset_name}': Removed {len(invalid_queries)} queries with no relevant docs.")

        self.data_loaded = True


TASKS_REGISTRY["CLARC"] = CLARC
