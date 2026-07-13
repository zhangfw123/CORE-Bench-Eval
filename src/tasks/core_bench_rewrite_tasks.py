"""
CORE-Bench Rewrite retrieval tasks (filter-mode).

Rewritten queries are from CORE-bench/data/Rewrite-LEVEL-{2,3}.
Corpus and qrels are shared from CORE-bench/data/LEVEL-{2,3}.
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

_FILTER_REWRITE_L2_ROOT = os.path.join(_DATA_ROOT, "Rewrite-LEVEL-2")
_FILTER_ORIG_L2_ROOT    = os.path.join(_DATA_ROOT, "LEVEL-2")
_FILTER_REWRITE_L3_ROOT = os.path.join(_DATA_ROOT, "Rewrite-LEVEL-3")
_FILTER_ORIG_L3_ROOT    = os.path.join(_DATA_ROOT, "LEVEL-3")


class _CoreRewriteRetrievalMixin:
    """
    Mixin providing load_data() for CORE-Bench rewrite tasks.

    - queries.jsonl : loaded from rewrite_dir (rewritten text)
    - corpus.jsonl  : loaded from corpus_dir  (filter original)
    - qrels.jsonl   : loaded from corpus_dir  (filter original)
    """

    rewrite_dir: str = ""
    corpus_dir: str = ""
    _EVAL_SPLIT_PREFIX = "test_"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not os.path.exists(self.rewrite_dir) or not os.path.exists(self.corpus_dir):
            return
        self._set_eval_splits()

    def _set_eval_splits(self):
        subfolders = sorted(
            d for d in os.listdir(self.rewrite_dir)
            if os.path.isdir(os.path.join(self.rewrite_dir, d))
        )
        self.metadata.eval_splits = [
            f"{self._EVAL_SPLIT_PREFIX}{repo}" for repo in subfolders
        ]

    def load_data(self, **kwargs):
        if self.data_loaded:
            return
        if not os.path.exists(self.rewrite_dir):
            raise FileNotFoundError(f"Rewrite dir not found: {self.rewrite_dir}")
        if not os.path.exists(self.corpus_dir):
            raise FileNotFoundError(f"Corpus dir not found: {self.corpus_dir}")
        self._set_eval_splits()

        self.corpus = {}
        self.queries = {}
        self.relevant_docs = {}
        self.filtered_queries_metadata = {}

        print(f">>> [Load] {self.metadata.name}: {len(self.metadata.eval_splits)} splits")

        for split_name in self.metadata.eval_splits:
            repo_name  = split_name[len(self._EVAL_SPLIT_PREFIX):]
            rewrite_rp = os.path.join(self.rewrite_dir, repo_name)
            orig_rp    = os.path.join(self.corpus_dir,  repo_name)

            self.corpus[split_name]        = {}
            self.queries[split_name]       = {}
            self.relevant_docs[split_name] = {}
            self.filtered_queries_metadata[split_name] = {}

            corpus_file = os.path.join(orig_rp, "corpus.jsonl")
            if os.path.exists(corpus_file):
                with open(corpus_file, encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        item = json.loads(line)
                        doc_id = str(item["_id"])
                        self.corpus[split_name][doc_id] = {"title": "", "text": item["text"]}

            queries_file = os.path.join(rewrite_rp, "queries.jsonl")
            if os.path.exists(queries_file):
                with open(queries_file, encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        item = json.loads(line)
                        q_id = str(item["_id"])
                        text = item["text"]
                        # keep the shorter rewrite when duplicates exist
                        if q_id not in self.queries[split_name] or len(text) < len(self.queries[split_name][q_id]):
                            self.queries[split_name][q_id] = text
                            if "filtered_corpus_id" in item:
                                self.filtered_queries_metadata[split_name][q_id] = item["filtered_corpus_id"]

            qrels_file = os.path.join(orig_rp, "qrels.jsonl")
            if os.path.exists(qrels_file):
                with open(qrels_file, encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        item = json.loads(line)
                        q_id   = str(item["query_id"])
                        doc_id = str(item["corpus_id"])
                        score  = int(item["score"])
                        if q_id not in self.relevant_docs[split_name]:
                            self.relevant_docs[split_name][q_id] = {}
                        self.relevant_docs[split_name][q_id][doc_id] = score

            valid_qids = set(self.relevant_docs[split_name].keys())
            for q_id in list(self.queries[split_name].keys()):
                if q_id not in valid_qids:
                    del self.queries[split_name][q_id]

        self.data_loaded = True
        print(f">>> [Load] Done: {self.metadata.name}")


# ══════════════════════════════════════════════════════════════════════════
# CORE-Bench-LEVEL-2 Rewrite tasks
# ══════════════════════════════════════════════════════════════════════════

class CORE_REWRITE_L2_SWEBenchProRetrieval(_CoreRewriteRetrievalMixin, AbsTaskRetrieval):
    rewrite_dir = os.path.join(_FILTER_REWRITE_L2_ROOT, "SWE-bench_Pro")
    corpus_dir  = os.path.join(_FILTER_ORIG_L2_ROOT,    "SWE-bench_Pro")
    metadata = TaskMetadata(
        name="CORE_REWRITE_L2_SWEBenchProRetrieval",
        description="CORE-Bench-LEVEL-2-Rewrite: rewritten-query filter-mode retrieval for SWE-bench Pro",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": _FILTER_REWRITE_L2_ROOT, "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


class CORE_REWRITE_L2_SWEBenchVerifiedRetrieval(_CoreRewriteRetrievalMixin, AbsTaskRetrieval):
    rewrite_dir = os.path.join(_FILTER_REWRITE_L2_ROOT, "SWE-bench_Verified")
    corpus_dir  = os.path.join(_FILTER_ORIG_L2_ROOT,    "SWE-bench_Verified")
    metadata = TaskMetadata(
        name="CORE_REWRITE_L2_SWEBenchVerifiedRetrieval",
        description="CORE-Bench-LEVEL-2-Rewrite: rewritten-query filter-mode retrieval for SWE-bench Verified",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": _FILTER_REWRITE_L2_ROOT, "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


class CORE_REWRITE_L2_SWEBenchLiveRetrieval(_CoreRewriteRetrievalMixin, AbsTaskRetrieval):
    rewrite_dir = os.path.join(_FILTER_REWRITE_L2_ROOT, "SWE-bench-Live")
    corpus_dir  = os.path.join(_FILTER_ORIG_L2_ROOT,    "SWE-bench-Live")
    metadata = TaskMetadata(
        name="CORE_REWRITE_L2_SWEBenchLiveRetrieval",
        description="CORE-Bench-LEVEL-2-Rewrite: rewritten-query filter-mode retrieval for SWE-bench Live",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": _FILTER_REWRITE_L2_ROOT, "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


class CORE_REWRITE_L2_SWEBenchPlusPlusRetrieval(_CoreRewriteRetrievalMixin, AbsTaskRetrieval):
    rewrite_dir = os.path.join(_FILTER_REWRITE_L2_ROOT, "SWE-Bench-plus-plus")
    corpus_dir  = os.path.join(_FILTER_ORIG_L2_ROOT,    "SWE-Bench-plus-plus")
    metadata = TaskMetadata(
        name="CORE_REWRITE_L2_SWEBenchPlusPlusRetrieval",
        description="CORE-Bench-LEVEL-2-Rewrite: rewritten-query filter-mode retrieval for SWE-bench++",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": _FILTER_REWRITE_L2_ROOT, "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


class CORE_REWRITE_L2_SWEBenchPlusRetrieval(_CoreRewriteRetrievalMixin, AbsTaskRetrieval):
    rewrite_dir = os.path.join(_FILTER_REWRITE_L2_ROOT, "SWE-bench-plus")
    corpus_dir  = os.path.join(_FILTER_ORIG_L2_ROOT,    "SWE-bench-plus")
    metadata = TaskMetadata(
        name="CORE_REWRITE_L2_SWEBenchPlusRetrieval",
        description="CORE-Bench-LEVEL-2-Rewrite: rewritten-query filter-mode retrieval for SWE-bench+",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": _FILTER_REWRITE_L2_ROOT, "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


class CORE_REWRITE_L2_MultiSWEBenchRetrieval(_CoreRewriteRetrievalMixin, AbsTaskRetrieval):
    rewrite_dir = os.path.join(_FILTER_REWRITE_L2_ROOT, "Multi-SWE-bench")
    corpus_dir  = os.path.join(_FILTER_ORIG_L2_ROOT,    "Multi-SWE-bench")
    metadata = TaskMetadata(
        name="CORE_REWRITE_L2_MultiSWEBenchRetrieval",
        description="CORE-Bench-LEVEL-2-Rewrite: rewritten-query filter-mode retrieval for Multi-SWE-bench",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": _FILTER_REWRITE_L2_ROOT, "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


class CORE_REWRITE_L2_SWEBenchMultilingualRetrieval(_CoreRewriteRetrievalMixin, AbsTaskRetrieval):
    rewrite_dir = os.path.join(_FILTER_REWRITE_L2_ROOT, "SWE-bench_Multilingual")
    corpus_dir  = os.path.join(_FILTER_ORIG_L2_ROOT,    "SWE-bench_Multilingual")
    metadata = TaskMetadata(
        name="CORE_REWRITE_L2_SWEBenchMultilingualRetrieval",
        description="CORE-Bench-LEVEL-2-Rewrite: rewritten-query filter-mode retrieval for SWE-bench Multilingual",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": _FILTER_REWRITE_L2_ROOT, "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


# ══════════════════════════════════════════════════════════════════════════
# CORE-Bench-LEVEL-3 Rewrite tasks
# ══════════════════════════════════════════════════════════════════════════

class CORE_REWRITE_L3_SWEBenchProRetrieval(_CoreRewriteRetrievalMixin, AbsTaskRetrieval):
    rewrite_dir = os.path.join(_FILTER_REWRITE_L3_ROOT, "SWE-bench_Pro")
    corpus_dir  = os.path.join(_FILTER_ORIG_L3_ROOT,    "SWE-bench_Pro")
    metadata = TaskMetadata(
        name="CORE_REWRITE_L3_SWEBenchProRetrieval",
        description="CORE-Bench-LEVEL-3-Rewrite: rewritten-query filter-mode retrieval for SWE-bench Pro",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": _FILTER_REWRITE_L3_ROOT, "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


class CORE_REWRITE_L3_SWEBenchVerifiedRetrieval(_CoreRewriteRetrievalMixin, AbsTaskRetrieval):
    rewrite_dir = os.path.join(_FILTER_REWRITE_L3_ROOT, "SWE-bench_Verified")
    corpus_dir  = os.path.join(_FILTER_ORIG_L3_ROOT,    "SWE-bench_Verified")
    metadata = TaskMetadata(
        name="CORE_REWRITE_L3_SWEBenchVerifiedRetrieval",
        description="CORE-Bench-LEVEL-3-Rewrite: rewritten-query filter-mode retrieval for SWE-bench Verified",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": _FILTER_REWRITE_L3_ROOT, "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


class CORE_REWRITE_L3_MultiSWEBenchRetrieval(_CoreRewriteRetrievalMixin, AbsTaskRetrieval):
    rewrite_dir = os.path.join(_FILTER_REWRITE_L3_ROOT, "Multi-SWE-bench")
    corpus_dir  = os.path.join(_FILTER_ORIG_L3_ROOT,    "Multi-SWE-bench")
    metadata = TaskMetadata(
        name="CORE_REWRITE_L3_MultiSWEBenchRetrieval",
        description="CORE-Bench-LEVEL-3-Rewrite: rewritten-query filter-mode retrieval for Multi-SWE-bench",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": _FILTER_REWRITE_L3_ROOT, "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


class CORE_REWRITE_L3_SWEBenchMultilingualRetrieval(_CoreRewriteRetrievalMixin, AbsTaskRetrieval):
    rewrite_dir = os.path.join(_FILTER_REWRITE_L3_ROOT, "SWE-bench_Multilingual")
    corpus_dir  = os.path.join(_FILTER_ORIG_L3_ROOT,    "SWE-bench_Multilingual")
    metadata = TaskMetadata(
        name="CORE_REWRITE_L3_SWEBenchMultilingualRetrieval",
        description="CORE-Bench-LEVEL-3-Rewrite: rewritten-query filter-mode retrieval for SWE-bench Multilingual",
        reference="https://www.swebench.com/",
        type="Retrieval", category="s2p",
        dataset={"path": _FILTER_REWRITE_L3_ROOT, "revision": "main"},
        eval_splits=[], eval_langs=["eng-Latn"], main_score="ndcg_at_10",
        date=None, form=None, domains=["Programming"],
        task_subtypes=["Code retrieval"], license=None,
        socioeconomic_status=None, annotations_creators=None,
        dialect=None, text_creation=None, bibtex_citation="",
        n_samples=None, avg_character_length=None,
    )


# ── Register all tasks ────────────────────────────────────────────────────
for _cls in [
    CORE_REWRITE_L2_SWEBenchProRetrieval,
    CORE_REWRITE_L2_SWEBenchVerifiedRetrieval,
    CORE_REWRITE_L2_SWEBenchLiveRetrieval,
    CORE_REWRITE_L2_SWEBenchPlusPlusRetrieval,
    CORE_REWRITE_L2_SWEBenchPlusRetrieval,
    CORE_REWRITE_L2_MultiSWEBenchRetrieval,
    CORE_REWRITE_L2_SWEBenchMultilingualRetrieval,
    CORE_REWRITE_L3_SWEBenchProRetrieval,
    CORE_REWRITE_L3_SWEBenchVerifiedRetrieval,
    CORE_REWRITE_L3_MultiSWEBenchRetrieval,
    CORE_REWRITE_L3_SWEBenchMultilingualRetrieval,
]:
    TASKS_REGISTRY[_cls.metadata.name] = _cls
