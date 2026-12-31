from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from mteb.encoder_interface import PromptType

from collect_results.collect_core_bench_results import collect_jsonl_task
from run_mteb import EvalArguments, get_model
from src.models import embeddinggemma2_worker as inference
from src.models.embeddinggemma2 import EmbeddingGemma2


class EmbeddingGemma2Tests(unittest.TestCase):
    def test_defaults_and_fp16_guard(self):
        args = EvalArguments(model="google/embeddinggemma-2")
        self.assertEqual((args.model_type, args.precision, args.batch_size), ("embeddinggemma2", "auto", 8))
        qwen = EvalArguments(model="Qwen/Qwen3-Embedding-0.6B")
        self.assertEqual((qwen.model_type, qwen.precision, qwen.batch_size), ("qwen3", "fp16", 128))
        with self.assertRaisesRegex(ValueError, "FP16"):
            get_model(args.model, precision="fp16")
        with self.assertRaisesRegex(ValueError, "mteb_model"):
            get_model(args.model, in_mteb=True)

    @patch.object(inference, "SentenceTransformer")
    def test_text_only_loading(self, constructor):
        constructor.return_value.prompts = {
            "CodeRetrieval": "task: code retrieval | query: ",
            "Document": "title: none | text: ",
        }
        for supported, expected in [(False, torch.float32), (True, torch.bfloat16)]:
            with patch("torch.cuda.is_available", return_value=True), patch(
                "torch.cuda.is_bf16_supported", return_value=supported
            ):
                encoder = inference.load_encoder("snapshot", "auto", revision="main")
            self.assertEqual(encoder.max_seq_length, 8192)
            kwargs = constructor.call_args.kwargs
            self.assertEqual(kwargs["model_kwargs"], {"torch_dtype": expected})
            self.assertEqual(kwargs["config_kwargs"], {"vision_config": None, "audio_config": None})
            self.assertEqual(kwargs["revision"], "main")

    def test_prompts_and_normalization(self):
        model = MagicMock()
        model.encode.return_value = torch.ones(2, 768, dtype=torch.bfloat16)
        vectors = inference.encode(model, ["a", "b"], True, 2)
        self.assertEqual(model.encode.call_args.kwargs["prompt_name"], "CodeRetrieval")
        self.assertEqual(vectors.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
        corpus = {"one": {"text": "  code\n"}, "two": "  indent"}
        docs = list(EmbeddingGemma2.prepare_core_corpus(corpus).values())
        inference.encode(model, docs, False, 2)
        self.assertEqual(model.encode.call_args.kwargs["prompt_name"], "Document")
        self.assertEqual(model.encode.call_args.args[0], ["  code\n", " indent"])
        docs[0] = ("f.py", "return x")
        inference.encode(model, docs, False, 2)
        self.assertIsNone(model.encode.call_args.kwargs["prompt_name"])
        self.assertEqual(model.encode.call_args.args[0], ["title: f.py | text: return x", "title: none | text:  indent"])
        model.encode.return_value[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Invalid"):
            inference.encode(model, docs, False, 2)

    def test_literal_media_tokens_stay_in_source_order(self):
        model = MagicMock()
        model.device = "cpu"
        model.max_seq_length = 8192
        model.prompts = {"Document": "title: none | text: "}
        model.encode.return_value = torch.eye(2, 768)
        model.return_value = {"sentence_embedding": torch.eye(3, 768)[2:]}
        code = "markers = ['<|image|>', '<|video|>', '<|audio|>']"
        docs = [("", "before"), ("", code), ("", "after")]
        vectors = inference.encode(model, docs, False, 2)
        self.assertEqual(model.encode.call_args.args[0], ["before", "after"])
        self.assertEqual(model.tokenizer.call_args.args[0], ["title: none | text: " + code])
        self.assertTrue(model.tokenizer.call_args.kwargs["split_special_tokens"])
        np.testing.assert_array_equal(vectors.argmax(axis=1), [0, 2, 1])

    def test_bridge(self):
        adapter = get_model("google/embeddinggemma-2", python="unused")
        self.assertEqual(adapter.mteb_model_meta.embed_dim, 768)
        adapter.worker = MagicMock()
        vectors = np.eye(2, 768, dtype=np.float32)
        adapter.worker.stdout.read.return_value = vectors.tobytes()
        result = adapter.encode(["x", "y"], prompt_type=PromptType.query)
        np.testing.assert_array_equal(result, vectors)
        np.testing.assert_array_equal(adapter.similarity(result, result).numpy(), np.eye(2))
        adapter.worker.stdout.read.return_value = b""
        with self.assertRaisesRegex(RuntimeError, "encoding failed"):
            adapter.encode(["x"], prompt_type=PromptType.passage)
        adapter.stop()
        self.assertIsNone(adapter.worker)


class CollectRepositoryPredictionsTests(unittest.TestCase):
    def test_default_subset_and_legacy_names(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "data" / "sample"
            repo.mkdir(parents=True)
            (repo / "qrels.jsonl").write_text('{"query_id":"q","corpus_id":"doc","score":1}\n')
            for prefix in ("default_test", "test"):
                pred = root / f"task_{prefix}_sample_predictions.json"
                pred.write_text('{"q":{"doc":0.9}}')
                rows = collect_jsonl_task("model", root, "group", "task", root, "data")
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["ndcg@10"], 1.0)
                pred.unlink()


if __name__ == "__main__":
    unittest.main()
