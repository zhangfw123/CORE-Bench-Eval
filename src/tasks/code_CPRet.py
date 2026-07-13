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

_SUBSETS = ["C2C", "T2C", "S2Full", "P2Dup"]
_LEVEL1_ROOT = os.environ.get("CORE_BENCH_LEVEL1_ROOT")
_DATASET_PATH = os.path.join(_LEVEL1_ROOT, "CPRet") if _LEVEL1_ROOT else "CPRet"


class CPRet(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CPRet",
        description="CPRet dataset for code retrieval evaluation",
        reference="https://github.com/coldchair/CPRet",
        dataset={
            "path": _DATASET_PATH,
            "revision": "main",
        },
        type="Retrieval",
        category="s2p",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs={s: ["eng-Latn"] for s in _SUBSETS},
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
            raise ValueError(f"Unknown CPRet subset(s): {unknown_subsets}")

        for subset in subsets:

            self.queries[subset] = {"test": {}}
            self.corpus[subset] = {"test": {}}
            self.relevant_docs[subset] = {"test": {}}

            c_path = os.path.join(dataset_path, f'{subset}-corpus')
            q_path = os.path.join(dataset_path, f'{subset}-queries')
            r_path = os.path.join(dataset_path, f'{subset}-qrels')


            ds_corpus = datasets.load_from_disk(c_path)['test']
            for item in ds_corpus:
                self.corpus[subset]["test"][str(item['_id'])] = {"text": item['text']}

            ds_queries = datasets.load_from_disk(q_path)['test']
            for item in ds_queries:
                self.queries[subset]["test"][str(item['_id'])] = item['text']

            ds_qrels = datasets.load_from_disk(r_path)['test']
            for item in ds_qrels:
                qid = str(item['query-id'])
                did = str(item['corpus-id'])
                score = item['score']
                if score > 0:
                    if qid not in self.relevant_docs[subset]["test"]:
                        self.relevant_docs[subset]["test"][qid] = {}
                    self.relevant_docs[subset]["test"][qid][did] = score

            # 过滤掉没有答案的 queries
            qids = list(self.queries[subset]["test"].keys())
            for qid in qids:
                if qid not in self.relevant_docs[subset]["test"]:
                    self.queries[subset]["test"].pop(qid)

        self.data_loaded = True

TASKS_REGISTRY["CPRet"] = CPRet
