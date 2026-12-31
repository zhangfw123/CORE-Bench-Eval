import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from openpyxl import load_workbook

from collect_results import collect_core_bench_results as collector


class CollectionTests(unittest.TestCase):
    def test_level1_graded_ties_and_empty_run(self):
        judgments = {"q": {"a": 3, "z": 1}, "empty": {"a": 1}}
        predictions = {"q": {"a": 1.0, "z": 1.0}, "empty": {}}
        rows = dict(collector.score_level1(predictions, judgments))
        # TREC breaks this tie in favor of z. Both grades affect the ideal DCG.
        discount = 1 / math.log2(3)
        self.assertAlmostEqual(rows["q"]["ndcg@10"], (1 + 3 * discount) / (3 + discount))
        self.assertEqual(rows["q"]["recall@100"], 1.0)
        self.assertEqual(rows["empty"]["ndcg@10"], 0.0)
        self.assertEqual(rows["empty"]["recall@100"], 0.0)
        # Repository rankings keep the original order for equal scores.
        self.assertEqual(collector.calculate_metrics(predictions["q"], {"a"})["ndcg@10"], 1.0)

    def test_nested_mteb_and_prediction_fallback_agree(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "model" / "no_revision_available"
            folder.mkdir(parents=True)
            config = {"type": "mteb", "tasks": ["demo"], "task_to_splits": {"demo": ["default"]}}
            native = {"scores": {"test": [{"hf_subset": "default", "ndcg_at_10": 0.63093, "recall_at_100": 1.0}]}}
            task_file = folder / "demo.json"
            task_file.write_text(json.dumps(native))
            (root / "demo_default_predictions.json").write_text('{"q": {"d": 1.0, "gold": 0.5}}')
            args = ("model", root, [collector.LEVEL1])
            with patch.dict(collector.BENCHMARKS, {collector.LEVEL1: config}), patch.object(
                collector, "load_level1_qrels", return_value={"q": {"gold": 1}}
            ) as lookup:
                df, saved = collector.collect_model_data(*args)
                lookup.assert_not_called()
                self.assertTrue(df.empty)
                self.assertEqual(saved[0]["Source"], "MTEB")
                for force in (True, False):
                    if not force:
                        task_file.unlink()
                    flat, extra = collector.collect_model_data(*args, rescore_l1=force)
                    subset = collector.build_subset_table(flat, extra).iloc[0]
                    for metric in collector.BOARD_METRICS:
                        self.assertEqual(subset[metric], saved[0][metric])
                    self.assertEqual(subset["Queries"], 1)

    def test_mteb_judgments_keep_positive_grades(self):
        splits = {"test": {10: {1: 0, 2: 3}, 20: {2: 0}}}
        with patch.dict(collector._level1_task_cache, {"single": splits, "multi": {"go": splits}}):
            for task, subset in [("single", "default"), ("multi", "go")]:
                self.assertEqual(collector.load_mteb_level1_qrels(task, subset), {"10": {"2": 3}})

    def test_incomplete_or_ambiguous_results(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = {"scores": {"test": [{"hf_subset": "go", "ndcg_at_10": 0.5, "recall_at_100": 0.6}]}}
            for rev in ("a", "b"):
                folder = root / "bm25s" / rev
                folder.mkdir(parents=True)
                (folder / "task.json").write_text(json.dumps(result))
                with self.assertRaises(ValueError):
                    collector.read_mteb_subsets(root, "task", ["go", "python"])
            with self.assertRaisesRegex(ValueError, "Multiple MTEB"):
                collector.read_mteb_subsets(root, "task", ["go"])
        with self.assertRaisesRegex(ValueError, "missing predictions"):
            collector.check_coverage({}, {"q": {"d"}}, "test")

    def test_equal_subsets_then_equal_tasks_and_query_counts(self):
        for level in (collector.LEVEL1, collector.LEVEL2, collector.LEVEL3 + "_REWRITE"):
            with self.subTest(level=level), patch.dict(collector.BENCHMARKS, {level: {"tasks": ["A", "B"]}}):
                data = []
                # Query IDs repeat across repositories. A has two unequal repositories and B has one.
                for task, split, n, value in [("A", "one", 3, 1.0), ("A", "two", 1, 0.0), ("B", "one", 1, 0.0)]:
                    for uid in range(n):
                        data.append(dict(benchmark=level, model="m", task=task, split=split, query_id=uid,
                                         **dict.fromkeys(collector.PRIMARY_METRICS, value)))
                subsets = collector.build_subset_table(pd.DataFrame(data), [])
                tasks = collector.build_task_table(subsets)
                self.assertEqual(tasks.iloc[0]["ndcg@10"], 0.5)
                overall = collector.build_overall_table(tasks)
                self.assertEqual(overall.iloc[0]["Queries"], 5)
                self.assertEqual(overall.iloc[0]["ndcg@10"], 0.25)
                self.assertEqual(collector.build_leaderboard(overall).iloc[0]["recall@100"], 25.0)
                partial = collector.build_overall_table(tasks.iloc[:1])
                self.assertTrue(collector.build_leaderboard(partial).empty)

    def test_workbook_level_averages_and_partial_models(self):
        native = []
        for level, config in collector.BENCHMARKS.items():
            for model in ("full", "partial"):
                if model == "partial" and level != collector.LEVEL2:
                    continue
                value = 0.12349 if level == collector.LEVEL1 else 0.24649
                for task in config["tasks"]:
                    native.append({"Model": model, "Benchmark": level, "Task": task, "Split": "test",
                                   "Source": "MTEB", "ndcg@10": value, "recall@100": 1.0})
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.xlsx"
            collector.export_to_excel(pd.DataFrame(), path, native)
            workbook = load_workbook(path, read_only=True)
            try:
                rows = list(workbook["Leaderboard"].values)
                board = {(m, group): score for m, group, score, _ in rows[1:]}
                self.assertAlmostEqual(board["full", "Original"], 20.549)
                self.assertAlmostEqual(board["full", "Rewritten"], 24.649)
                self.assertNotIn(("partial", "Original"), board)
                self.assertNotIn(("partial", "Rewritten"), board)
            finally:
                workbook.close()


if __name__ == "__main__":
    unittest.main()
