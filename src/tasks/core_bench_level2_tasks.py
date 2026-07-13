"""
CORE-Bench-LEVEL-2 retrieval tasks.

These tasks point to the packaged CORE-Bench data directory:
  CORE-bench/data/LEVEL-2/
"""
import os
import json
import logging

from mteb.abstasks.AbsTaskRetrieval import AbsTaskRetrieval
from mteb.abstasks.TaskMetadata import TaskMetadata
from mteb.overview import TASKS_REGISTRY

logger = logging.getLogger(__name__)

_TASKS_DIR = os.path.dirname(os.path.abspath(__file__))
_CORE_BENCH_ROOT = os.path.abspath(os.path.join(_TASKS_DIR, "..", "..", ".."))
_DATA_ROOT = os.environ.get("CORE_BENCH_DATA_ROOT", os.path.join(_CORE_BENCH_ROOT, "data"))
_L2_ROOT = os.path.join(_DATA_ROOT, "LEVEL-2")


class _CoreL2RetrievalMixin:
    """Shared load_data logic for all CORE-Bench-LEVEL-2 tasks."""

    data_dir: str = ""
    _EVAL_SPLIT_PREFIX = "test_"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not os.path.exists(self.data_dir):
            return
        self._set_eval_splits()

    def _set_eval_splits(self):
        subfolders = sorted(
            d for d in os.listdir(self.data_dir)
            if os.path.isdir(os.path.join(self.data_dir, d))
        )
        self.metadata.eval_splits = [
            f"{self._EVAL_SPLIT_PREFIX}{repo}" for repo in subfolders
        ]

    def load_data(self, **kwargs):
        if self.data_loaded:
            return
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"Data dir not found: {self.data_dir}")
        self._set_eval_splits()

        self.corpus = {}
        self.queries = {}
        self.relevant_docs = {}
        self.filtered_queries_metadata = {}

        print(f">>> [Load] {self.metadata.name}: {len(self.metadata.eval_splits)} splits")

        for split_name in self.metadata.eval_splits:
            repo_name = split_name[len(self._EVAL_SPLIT_PREFIX):]
            repo_path = os.path.join(self.data_dir, repo_name)

            self.corpus[split_name] = {}
            self.queries[split_name] = {}
            self.relevant_docs[split_name] = {}
            self.filtered_queries_metadata[split_name] = {}

            corpus_file = os.path.join(repo_path, "corpus.jsonl")
            if os.path.exists(corpus_file):
                with open(corpus_file, encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        item = json.loads(line)
                        doc_id = str(item["_id"])
                        self.corpus[split_name][doc_id] = {"title": "", "text": item["text"]}

            queries_file = os.path.join(repo_path, "queries.jsonl")
            if os.path.exists(queries_file):
                with open(queries_file, encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        item = json.loads(line)
                        q_id = str(item["_id"])
                        self.queries[split_name][q_id] = item["text"]
                        if "filtered_corpus_id" in item:
                            self.filtered_queries_metadata[split_name][q_id] = item["filtered_corpus_id"]

            qrels_file = os.path.join(repo_path, "qrels.jsonl")
            if os.path.exists(qrels_file):
                with open(qrels_file, encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        item = json.loads(line)
                        q_id = str(item["query_id"])
                        doc_id = str(item["corpus_id"])
                        score = int(item["score"])
                        if q_id not in self.relevant_docs[split_name]:
                            self.relevant_docs[split_name][q_id] = {}
                        self.relevant_docs[split_name][q_id][doc_id] = score

            valid_qids = set(self.relevant_docs[split_name].keys())
            cleaned = 0
            for q_id in list(self.queries[split_name].keys()):
                if q_id not in valid_qids:
                    del self.queries[split_name][q_id]
                    cleaned += 1
            if cleaned > 0:
                print(f"  [{repo_name}] Cleaned {cleaned} queries (missing in qrels).")


        self.data_loaded = True
        print(f">>> [Load] Done: {self.metadata.name}")


# ── Task classes ──────────────────────────────────────────────────────────

class CORE_L2_SWEBenchProRetrieval(_CoreL2RetrievalMixin, AbsTaskRetrieval):
    data_dir = os.path.join(_L2_ROOT, "SWE-bench_Pro")
    metadata = TaskMetadata(
        name="CORE_L2_SWEBenchProRetrieval",
        description="CORE-Bench-LEVEL-2: filter-mode repo-level retrieval for SWE-bench Pro",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": os.path.join(_L2_ROOT, "SWE-bench_Pro"), "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


class CORE_L2_SWEBenchVerifiedRetrieval(_CoreL2RetrievalMixin, AbsTaskRetrieval):
    data_dir = os.path.join(_L2_ROOT, "SWE-bench_Verified")
    metadata = TaskMetadata(
        name="CORE_L2_SWEBenchVerifiedRetrieval",
        description="CORE-Bench-LEVEL-2: filter-mode repo-level retrieval for SWE-bench Verified",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": os.path.join(_L2_ROOT, "SWE-bench_Verified"), "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


class CORE_L2_SWEBenchLiveRetrieval(_CoreL2RetrievalMixin, AbsTaskRetrieval):
    data_dir = os.path.join(_L2_ROOT, "SWE-bench-Live")
    metadata = TaskMetadata(
        name="CORE_L2_SWEBenchLiveRetrieval",
        description="CORE-Bench-LEVEL-2: filter-mode repo-level retrieval for SWE-bench Live",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": os.path.join(_L2_ROOT, "SWE-bench-Live"), "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


class CORE_L2_SWEBenchPlusPlusRetrieval(_CoreL2RetrievalMixin, AbsTaskRetrieval):
    data_dir = os.path.join(_L2_ROOT, "SWE-Bench-plus-plus")
    metadata = TaskMetadata(
        name="CORE_L2_SWEBenchPlusPlusRetrieval",
        description="CORE-Bench-LEVEL-2: filter-mode repo-level retrieval for SWE-bench++",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": os.path.join(_L2_ROOT, "SWE-Bench-plus-plus"), "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


class CORE_L2_SWEBenchPlusRetrieval(_CoreL2RetrievalMixin, AbsTaskRetrieval):
    data_dir = os.path.join(_L2_ROOT, "SWE-bench-plus")
    metadata = TaskMetadata(
        name="CORE_L2_SWEBenchPlusRetrieval",
        description="CORE-Bench-LEVEL-2: filter-mode repo-level retrieval for SWE-bench+",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": os.path.join(_L2_ROOT, "SWE-bench-plus"), "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


class CORE_L2_MultiSWEBenchRetrieval(_CoreL2RetrievalMixin, AbsTaskRetrieval):
    data_dir = os.path.join(_L2_ROOT, "Multi-SWE-bench")
    metadata = TaskMetadata(
        name="CORE_L2_MultiSWEBenchRetrieval",
        description="CORE-Bench-LEVEL-2: filter-mode repo-level retrieval for Multi-SWE-bench",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": os.path.join(_L2_ROOT, "Multi-SWE-bench"), "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


class CORE_L2_SWEBenchMultilingualRetrieval(_CoreL2RetrievalMixin, AbsTaskRetrieval):
    data_dir = os.path.join(_L2_ROOT, "SWE-bench_Multilingual")
    metadata = TaskMetadata(
        name="CORE_L2_SWEBenchMultilingualRetrieval",
        description="CORE-Bench-LEVEL-2: filter-mode repo-level retrieval for SWE-bench Multilingual",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": os.path.join(_L2_ROOT, "SWE-bench_Multilingual"), "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


# ── Register all tasks ────────────────────────────────────────────────────
for _cls in [
    CORE_L2_SWEBenchProRetrieval,
    CORE_L2_SWEBenchVerifiedRetrieval,
    CORE_L2_SWEBenchLiveRetrieval,
    CORE_L2_SWEBenchPlusPlusRetrieval,
    CORE_L2_SWEBenchPlusRetrieval,
    CORE_L2_MultiSWEBenchRetrieval,
    CORE_L2_SWEBenchMultilingualRetrieval,
]:
    TASKS_REGISTRY[_cls.metadata.name] = _cls
