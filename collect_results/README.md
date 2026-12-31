# CORE-Bench result collection

From the repository root, use the [evaluation environment and data paths](../README.md#environment).

```bash
python collect_results/collect_core_bench_results.py \
  --model_dirs results/Qwen3-Embedding-0.6B results/bm25 \
  --output_file core_bench_results.xlsx
```

The default covers all five groups. To select individual groups, pass one or more names after `--benchmarks`.

| Group | Tasks | Within each task |
|---|---:|---|
| `CORE_BENCH_LEVEL1` | 11 | Mean of the MTEB test subsets |
| `CORE_BENCH_LEVEL2` | 7 | Mean over repositories |
| `CORE_BENCH_LEVEL3` | 4 | Mean over repositories |
| `CORE_BENCH_LEVEL2_REWRITE` | 7 | Mean over repositories |
| `CORE_BENCH_LEVEL3_REWRITE` | 4 | Mean over repositories |

## L1 inputs

For each task the collector first looks for `<model-dir>/<model>/<revision>/<task>.json`. It reads one `scores.test` entry for each expected `hf_subset`, including the default subset of single-subset tasks. Use one model and revision per directory. The collector rejects duplicate task JSONs, missing subsets and missing leaderboard metrics.

When a task JSON is absent, the collector uses flat `<task>_<subset>[_test]_predictions.json` files and the original judgments. Pass `--rescore_l1` to use this path for all L1 tasks. This requires the [L1 datasets](../README.md#data-setup). The collector preserves graded judgments, uses `pytrec_eval` for ranking ties and NDCG, and rounds each subset score to five decimals as in MTEB 1.38.9. Retain the full MTEB retrieval depth when exporting predictions so a tie at a metric cutoff can be resolved.

## L2 and L3 inputs

Keep the repository prediction files produced by `run_mteb.py` or `run_bm25.py`. Both `<task>_default_test_<repo>_predictions.json` and `<task>_test_<repo>_predictions.json` are supported. The collector uses the original level's `qrels.jsonl` for both query sets. It keeps prediction order on tied scores, computes binary metrics for each labeled query and averages within the repository.

## Reading the workbook

- **Leaderboard** reports NDCG@10 and Recall@100 as percentages for complete groups. Original requires all three original levels. Rewritten requires both rewritten levels. The collector averages unrounded level scores and prints the results to one decimal place.
- **Overall** gives each completed task equal weight and reports task coverage. Incomplete groups are useful for diagnostics and excluded from Leaderboard.
- **ByTask** gives equal weight to the subsets or repositories within each task.
- **BySubset** shows the underlying scores and whether they came from MTEB or predictions.
- **PerQuery** contains rows for flat predictions only. The collector counts queries separately in each subset or repository, even when IDs repeat. Counts unavailable from native MTEB JSONs are left blank.

All score sheets except Leaderboard use the 0–1 scale. A partial set of prediction files excludes that task. Missing labeled queries inside a file raise an error. Use the complete benchmark data tree for publication. Coverage checks use the repositories present in that tree.
