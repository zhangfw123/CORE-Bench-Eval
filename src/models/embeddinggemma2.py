"""MTEB bridge to an isolated EmbeddingGemma 2 inference process."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from mteb.encoder_interface import PromptType
from mteb.model_meta import ModelMeta


class EmbeddingGemma2:
    def __init__(self, model_name, precision="auto", revision=None, python=None):
        if precision not in {"auto", "bf16", "fp32"}:
            raise ValueError("EmbeddingGemma 2 supports auto, bf16 and fp32. FP16 is unsafe.")
        self.python = python or os.environ.get("EMBEDDINGGEMMA_PYTHON")
        if not self.python:
            raise ValueError("Set EMBEDDINGGEMMA_PYTHON to the Python executable in the inference environment")
        self.config = dict(model_name=model_name, precision=precision, revision=revision)
        self.worker = None
        self.mteb_model_meta = ModelMeta(
            name="google/embeddinggemma-2", revision=revision, release_date=None,
            languages=None, n_parameters=270_000_000, memory_usage_mb=None,
            max_tokens=8192, embed_dim=768, license="apache-2.0", open_weights=True,
            public_training_code=None, public_training_data=None, framework=["PyTorch"],
            similarity_fn_name="cosine", use_instructions=True, training_datasets=None,
        )

    def _send(self, **values):
        self.worker.stdin.write(json.dumps(values, ensure_ascii=False).encode() + b"\n")
        self.worker.stdin.flush()

    def start(self):
        if self.worker is not None:
            return
        script = Path(__file__).with_name("embeddinggemma2_worker.py")
        self.worker = subprocess.Popen(
            [self.python, "-I", str(script)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        try:
            self._send(**self.config)
            if self.worker.stdout.readline() != b"ready\n":
                raise RuntimeError("EmbeddingGemma 2 failed to initialize. Check the worker traceback.")
        except BaseException:
            self.stop()
            raise

    def stop(self):
        if self.worker is None:
            return
        worker, self.worker = self.worker, None
        worker.stdin.close()
        worker.stdout.close()
        try:
            worker.wait(timeout=30)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()

    @staticmethod
    def prepare_core_corpus(corpus):
        # Pass (title, text) through MTEB without flattening titles or stripping code indentation.
        # AbsTaskRetrieval prepends a single space to untitled, string-valued L1 documents.
        return {
            uid: (doc.get("title") or "", doc["text"]) if isinstance(doc, dict)
            else ("", doc.removeprefix(" "))
            for uid, doc in corpus.items()
        }

    def encode(self, sentences, *, prompt_type, batch_size=8, **kwargs):
        if prompt_type not in (PromptType.query, PromptType.passage):
            raise ValueError("Expected a query or passage prompt type")
        if not sentences:
            return np.empty((0, 768), dtype=np.float32)
        query = prompt_type == PromptType.query
        if not query:
            sentences = [("", s) if isinstance(s, str) else s for s in sentences]
        self.start()
        try:
            self._send(texts=sentences, query=query, batch_size=batch_size)
            size = len(sentences) * 768 * np.dtype(np.float32).itemsize
            payload = self.worker.stdout.read(size)
            if len(payload) != size:
                raise EOFError("Incomplete embedding batch")
            return np.frombuffer(payload, dtype=np.float32).reshape(len(sentences), 768)
        except (EOFError, BrokenPipeError, ValueError) as exc:
            raise RuntimeError("EmbeddingGemma 2 encoding failed. Check the worker traceback.") from exc

    @staticmethod
    def similarity(queries, corpus):
        # Both operands are normalized FP32 arrays. Keep the score matrix on the CPU.
        return torch.from_numpy(queries @ corpus.T)
