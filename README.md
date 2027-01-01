<p align="center">
  <a href="https://zhangfw123.github.io/CORE-Bench-Eval/"><img src="assets/core-bench.svg" alt="CORE-Bench · Code retrieval for coding agents · EMNLP 2026" width="100%"></a>
</p>

<p align="center">
  <a href="https://zhangfw123.github.io/CORE-Bench-Eval/"><strong>🏆 Leaderboard</strong></a> &nbsp;·&nbsp;
  <a href="https://aclanthology.org/2026.emnlp-main.1604/">Paper</a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2606.11864">arXiv</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/zhangfw123/CORE-Bench">Dataset</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#citation">Cite</a>
</p>

**CORE-Bench** measures how well retrievers find the code, tests and documentation a coding agent needs to resolve an issue or implement a feature.

## Leaderboard

**Top 5** on original queries, ranked by NDCG@10. Each score is the mean of L2 and L3 (%).

| Rank | Method | NDCG@10 ↑ | Recall@100 ↑ | Params |
|:---:|:---|---:|---:|---:|
| 🥇 | **Qwen3-8B-SFT** | **41.5** | **63.9** | 8B |
| 🥈 | Qwen3-4B-SFT | 39.8 | 63.8 | 4B |
| 🥉 | [Lupa 68M](https://github.com/zhangfw123/CORE-Bench-Eval/issues/3) † | 36.2 | 53.6 | 68M |
| 4 | Qwen3-0.6B-SFT | 35.5 | 56.9 | 0.6B |
| 5 | [ClickHouse Loom](https://github.com/zhangfw123/CORE-Bench-Eval/issues/2) | 34.1 | 44.9 | 33M |

† We kept all 5,061 L2 queries for Lupa. [The author found 97 of them in the training data](https://github.com/zhangfw123/CORE-Bench-Eval/issues/3#issuecomment-8280048305) and reported no overlap on L3.

[**Compare all 19 methods →**](https://zhangfw123.github.io/CORE-Bench-Eval/#all) &nbsp;·&nbsp; [Embedding only](https://zhangfw123.github.io/CORE-Bench-Eval/#embedding) &nbsp;·&nbsp; [Embedding + harness](https://zhangfw123.github.io/CORE-Bench-Eval/#harness) &nbsp;·&nbsp; [Reranker](https://zhangfw123.github.io/CORE-Bench-Eval/#reranker)

<details>
<summary><strong>Original queries</strong> · 19 methods</summary>

NDCG@10 / Recall@100 (%)

| Method | Params | L2–L3 avg. | L1–L3 avg. | L1 | L2 | L3 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B-SFT | 8B | **41.5** / **63.9** | **48.7** / **73.4** | 63.0 / 92.5 | **32.8** / **66.4** | **50.2** / 61.4 |
| Qwen3-4B-SFT | 4B | 39.8 / 63.8 | 46.4 / 72.7 | 59.8 / 90.5 | 30.3 / 66.0 | 49.2 / **61.6** |
| [Lupa 68M](https://github.com/zhangfw123/CORE-Bench-Eval/issues/3) | 68M | 36.2 / 53.6 † | — | — | 30.3 / 58.8 † | 42.0 / 48.4 |
| Qwen3-0.6B-SFT | 0.6B | 35.5 / 56.9 | 43.0 / 68.1 | 58.1 / 90.3 | 26.5 / 59.4 | 44.5 / 54.4 |
| [ClickHouse Loom](https://github.com/zhangfw123/CORE-Bench-Eval/issues/2) | 33M | 34.1 / 44.9 | — | — | 29.1 / 51.7 | 39.1 / 38.1 |
| SweRankEmbed-Large | 7B | 28.4 / 47.2 | 34.0 / 57.9 | 45.4 / 79.1 | 22.4 / 52.1 | 34.4 / 42.4 |
| Qwen3-Embedding-8B | 8B | 27.4 / 44.8 | 42.2 / 62.1 | 71.7 / **96.9** | 20.3 / 48.0 | 34.4 / 41.5 |
| F2LLM-v2-8B | 8B | 26.4 / 41.5 | 38.9 / 58.3 | 63.8 / 91.9 | 19.0 / 45.8 | 33.8 / 37.2 |
| e5-mistral-7b-instruct | 7B | 26.1 / 48.1 | 35.6 / 60.9 | 54.7 / 86.4 | 18.3 / 51.7 | 33.9 / 44.4 |
| Qwen3-Embedding-4B | 4B | 25.5 / 43.8 | 41.3 / 61.5 | **72.7** / **96.9** | 18.3 / 46.9 | 32.8 / 40.8 |
| C2LLM-7B | 7B | 24.8 / 42.9 | 40.7 / 60.9 | 72.4 / 96.7 | 16.7 / 44.9 | 32.9 / 41.0 |
| Qwen3-Embedding-0.6B | 0.6B | 24.8 / 42.8 | 38.8 / 60.1 | 66.9 / 94.7 | 17.0 / 45.5 | 32.6 / 40.2 |
| jina-code-embeddings-1.5b | 1.5B | 24.3 / 45.6 | 34.9 / 60.0 | 56.2 / 88.7 | 17.0 / 48.5 | 31.6 / 42.7 |
| [CodeNib (Hybrid)](https://github.com/zhangfw123/CORE-Bench-Eval/issues/1#issuecomment-8151610945) | 137M | 23.2 / 42.6 | — | — | 17.8 / 46.7 | 28.7 / 38.5 |
| [EmbeddingGemma 2](#embeddinggemma-2) | 270M | 18.3 / 33.8 | 35.2 / 53.7 | 68.9 / 93.6 | 12.9 / 36.7 | 23.7 / 30.9 |
| CodeRankEmbed | 137M | 17.3 / 30.7 | 27.3 / 46.7 | 47.4 / 78.6 | 12.1 / 32.9 | 22.5 / 28.6 |
| BM25 | — | 16.8 / 34.4 | 22.7 / 45.3 | 34.7 / 67.0 | 13.0 / 38.8 | 20.5 / 30.1 |
| bge-m3 | 568M | 6.6 / 15.4 | 12.4 / 28.2 | 23.8 / 53.8 | 4.6 / 18.3 | 8.7 / 12.5 |
| gte-Qwen2-1.5B-instruct | 1.5B | 5.8 / 15.4 | 14.3 / 31.3 | 31.3 / 63.0 | 3.5 / 15.9 | 8.1 / 14.9 |

The CORE-Bench team evaluated four methods independently. The [paper](https://aclanthology.org/2026.emnlp-main.1604/) reports the other 15 methods, including BM25 in the appendix. A dash marks an unreported score. The L1–L3 average requires all three levels.

- **Embedding only** · We ran [EmbeddingGemma 2](#embeddinggemma-2) across all five groups.
- **Embedding + harness** · [CodeNib (Hybrid)](https://github.com/zhangfw123/CORE-Bench-Eval/issues/1#issuecomment-8151610945) combines BM25 and CodeRankEmbed with reciprocal rank fusion. [ClickHouse Loom](https://github.com/ClickHouse/loom/tree/458dcd4fce22e5fb99deb060f325507ce6a4263b) indexes each issue’s base commit with [BGE-small-en-v1.5](https://huggingface.co/Qdrant/bge-small-en-v1.5-onnx-q/tree/aa8f8b060edb00e03bfdd08813a2949946c8ba55). Our [adapter](#clickhouse-loom) maps ranked source ranges to eligible L2 and L3 chunks.
- **Reranker** · [Lupa 68M](https://huggingface.co/bartlomein/lupa-68m/tree/ddc535064f14c8ab15755c55571684ba89c33f17) is a cross-encoder. We scored every eligible query–chunk pair on L2 and L3 with a 1,024-token limit and no first-stage retrieval.

</details>

<details>
<summary><strong>Rewritten queries</strong> · 16 methods</summary>

NDCG@10 / Recall@100 (%)

| Method | Params | L2–L3 avg. | L2 | L3 |
|---|---:|---:|---:|---:|
| Qwen3-8B-SFT | 8B | **36.8** / 60.7 | **29.2** / 64.0 | **44.4** / 57.4 |
| Qwen3-4B-SFT | 4B | 35.7 / **61.2** | 27.3 / **64.3** | 44.1 / **58.1** |
| Qwen3-0.6B-SFT | 0.6B | 32.8 / 55.3 | 25.5 / 58.6 | 40.2 / 52.0 |
| SweRankEmbed-Large | 7B | 27.7 / 45.6 | 21.7 / 49.7 | 33.6 / 41.5 |
| e5-mistral-7b-instruct | 7B | 24.6 / 45.9 | 17.4 / 49.9 | 31.8 / 42.0 |
| F2LLM-v2-8B | 8B | 24.3 / 39.1 | 17.8 / 43.3 | 30.8 / 34.9 |
| Qwen3-Embedding-4B | 4B | 24.2 / 42.8 | 17.3 / 46.2 | 31.1 / 39.3 |
| Qwen3-Embedding-8B | 8B | 24.0 / 41.7 | 17.2 / 45.1 | 30.8 / 38.4 |
| Qwen3-Embedding-0.6B | 0.6B | 23.8 / 42.3 | 16.5 / 45.5 | 31.1 / 39.2 |
| jina-code-embeddings-1.5b | 1.5B | 21.9 / 42.8 | 14.9 / 46.4 | 28.9 / 39.2 |
| C2LLM-7B | 7B | 21.5 / 39.6 | 14.5 / 41.4 | 28.4 / 37.8 |
| CodeRankEmbed | 137M | 20.0 / 34.6 | 13.8 / 37.9 | 26.2 / 31.4 |
| [EmbeddingGemma 2](#embeddinggemma-2) | 270M | 16.8 / 32.1 | 12.3 / 34.9 | 21.3 / 29.4 |
| BM25 | — | 16.8 / 34.0 | 13.8 / 39.3 | 19.8 / 28.7 |
| gte-Qwen2-1.5B-instruct | 1.5B | 6.9 / 16.9 | 4.3 / 18.2 | 9.5 / 15.7 |
| bge-m3 | 568M | 5.8 / 13.3 | 3.9 / 15.3 | 7.8 / 11.4 |

</details>

## Benchmark Overview

| Level | Retrieval task | Queries | Corpus items |
|:---|:---|---:|---:|
| **L1** · Code understanding | Match text and code across 11 retrieval tasks | 172,961 | 2,412,296 |
| **L2** · Issue-to-edit localization | Find the files or chunks that need editing | 5,061 | 9,377,120 |
| **L3** · Broader context retrieval | Find related code, tests, docs and configuration | 2,580 | 2,609,581 |

L2 covers 632 repositories and L3 covers 97. Rewritten queries use the same code and relevance labels as the original queries.

<details>
<summary><strong>Registered benchmarks</strong> · CLI names and task groups</summary>

| Benchmark name | Included tasks |
|---|---|
| `CORE_BENCH_LEVEL1` | 11 tasks from original benchmarks |
| `CORE_BENCH_LEVEL2` | SWE-bench Pro, Verified, Live, SWE-Bench++, SWE-bench+, Multi-SWE-bench, and SWE-bench Multilingual |
| `CORE_BENCH_LEVEL3` | SWE-bench Pro, Verified, Multi-SWE-bench, and SWE-bench Multilingual |
| `CORE_BENCH_LEVEL2_REWRITE` | Rewritten queries for all registered Level-2 tasks |
| `CORE_BENCH_LEVEL3_REWRITE` | Rewritten queries for all registered Level-3 tasks |

</details>

## Quick start

Run the Qwen3 embedding baseline and export scores for the original L2 and L3 queries.

```bash
git clone https://github.com/zhangfw123/CORE-Bench-Eval.git
cd CORE-Bench-Eval
```

### Environment

Use a Python environment with a [PyTorch build](https://pytorch.org/get-started/previous-versions/) compatible with your hardware. The reference setup uses PyTorch 2.10.0.

```bash
python -m pip install transformers==4.57.6 sentence-transformers==5.1.2 \
  mteb==1.38.9 pytrec-eval-terrier==0.5.10 datasets==3.2.0 bm25s==0.2.14 \
  pandas==2.3.3 openpyxl==3.1.5
```

### Data Setup

From the evaluation repository root, use Git LFS to download the [dataset](https://huggingface.co/datasets/zhangfw123/CORE-Bench) into a sibling directory. If you already have a copy, set `CORE_BENCH_DATA_ROOT` to its `data/` directory.

```bash
git lfs install
git clone https://huggingface.co/datasets/zhangfw123/CORE-Bench ../CORE-Bench
export CORE_BENCH_DATA_ROOT="$PWD/../CORE-Bench/data"
```

<details>
<summary>Data layout and separate L1 setup</summary>

```text
$CORE_BENCH_DATA_ROOT/
  LEVEL-2/<dataset>/<repository>/
  LEVEL-3/<dataset>/<repository>/
  Rewrite-LEVEL-2/<dataset>/<repository>/
  Rewrite-LEVEL-3/<dataset>/<repository>/
```

Each repository directory contains `corpus.jsonl`, `queries.jsonl`, and `qrels.jsonl`. Rewrite directories provide replacement queries and reuse the original corpus and qrels.

The custom CLARC and CPRet Level-1 data can be stored separately:

```bash
export CORE_BENCH_LEVEL1_ROOT=/path/to/Code-Retrieval-Bench/LEVEL-1
```

The other nine Level-1 tasks use their revision-pinned MTEB/Hugging Face dataset loaders and the standard Hugging Face cache.

</details>

### Dense Retrieval

```bash
bash scripts/run_core_bench.sh \
  Qwen/Qwen3-Embedding-0.6B Qwen3-Embedding-0.6B \
  CORE_BENCH_LEVEL2 CORE_BENCH_LEVEL3
```

Pass one or more benchmark names. Omitting them runs all five groups, including L1.

<details>
<summary>Full Python command for Qwen3-Embedding-0.6B on L2</summary>

```bash
python run_mteb.py \
  --model Qwen/Qwen3-Embedding-0.6B \
  --model_type qwen3 \
  --precision fp16 \
  --batch_size 16 \
  --benchmark CORE_BENCH_LEVEL2 \
  --model_kwargs '{"max_length":8192,"pooler_type":"last","do_norm":true,"add_eos_id":true,"use_instruction":true,"instruction_template":"Instruct: {task_description}\nQuery: {query}","instruction_dict_path":"instruction/task_prompts_multilingual.json","trust_remote_code":true}' \
  --run_kwargs '{"save_predictions":true,"top_k":50000}' \
  --output_dir results/Qwen3-Embedding-0.6B
```

</details>

### EmbeddingGemma 2

We evaluated [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2/tree/f9972ac22e696a105c482202646979e33e4b5a1e) in BF16 using the 270M text encoder of the 740M model. We split the full run across eight devices, reused embeddings for identical inputs and ranked candidates by FP32 cosine similarity. We rescored the saved predictions using the [paper’s aggregation procedure](#leaderboard-scoring). Batch size and tie ordering can cause small score differences.

L1 covers all 11 tasks in the current [task registry](src/custom_benchmarks.py). The paper’s [dataset statistics](https://arxiv.org/html/2606.11864v1#A1) count 172,961 queries. The [L1 results](https://arxiv.org/html/2606.11864v1#A7) include 6,000 additional CodeSearchNetRetrieval queries. After excluding eight CPRet queries with no positive labels, the evaluation covers 178,953 queries. Each query set (original and rewritten) covers 5,061 L2 and 2,580 L3 queries.

Use the [Google text-only configuration](https://huggingface.co/google/embeddinggemma-2#best-practices) for code retrieval. The encoder uses 270M active text parameters, a context of 8,192 tokens, and all 768 output dimensions. Queries use `CodeRetrieval`, untitled passages use `Document`, and titled passages use the model card's title template. The worker selects BF16 on supported GPUs and FP32 otherwise. FP16 is unsupported.

Code can contain literal strings like `<|image|>`, `<|audio|>` or `<|video|>`. For those inputs the worker uses the model's [text tokenizer](https://huggingface.co/docs/transformers/main_classes/tokenizer) with `split_special_tokens=True` and runs the same Sentence Transformer modules. This keeps the source text intact without requiring media attachments.

Keep the evaluation environment above active. Install a hardware-compatible PyTorch build and the newer model libraries in a separate environment. The example uses the default PyTorch wheel. Set up the data roots as described above.

```bash
python -m venv .venv/embeddinggemma2
export EMBEDDINGGEMMA_PYTHON="$PWD/.venv/embeddinggemma2/bin/python"
"$EMBEDDINGGEMMA_PYTHON" -m pip install torch==2.10.0
"$EMBEDDINGGEMMA_PYTHON" -m pip install sentence-transformers==6.3.0 transformers==5.27.1

bash scripts/run_core_bench.sh google/embeddinggemma-2 embeddinggemma-2 \
  CORE_BENCH_LEVEL2 CORE_BENCH_LEVEL3
```

Omit the group names to run all five groups. The helper retains the top 50,000 results before filtering for L2 and L3. L1 has no query-specific filter and uses the largest MTEB cutoff of 1,000. Use `CUDA_VISIBLE_DEVICES` to limit the devices used by the Sentence Transformers worker pool. Reduce `EMBEDDINGGEMMA_BATCH_SIZE` from its default of 8 if memory is limited.

For a local snapshot set `CORE_BENCH_MODEL_TYPE=embeddinggemma2` when invoking the helper, or pass `--model_type embeddinggemma2` directly. To pin a model revision, use the standard entry point.

```bash
python run_mteb.py \
  --model google/embeddinggemma-2 --model_type embeddinggemma2 \
  --model_kwargs '{"revision":"f9972ac22e696a105c482202646979e33e4b5a1e"}' \
  --benchmark CORE_BENCH_LEVEL2 --precision auto --batch_size 8 \
  --run_kwargs '{"save_predictions":true,"top_k":50000}' \
  --output_dir results/embeddinggemma-2
```

### BM25

```bash
python run_bm25.py --benchmark CORE_BENCH_LEVEL2 --output_dir results/bm25
python run_bm25.py --benchmark CORE_BENCH_LEVEL3 --output_dir results/bm25
```

### ClickHouse Loom

**Leaderboard run.** We ran [Loom at `458dcd4`](https://github.com/ClickHouse/loom/tree/458dcd4fce22e5fb99deb060f325507ce6a4263b) on all 5,061 original L2 queries. All 2,580 original L3 queries have the same issue, text and eligible chunk texts as their L2 counterparts. We replayed the saved source ranges against L3’s own chunk IDs before breaking ties and scored the rankings with L3’s relevance judgments. The [runner below](https://github.com/zhangfw123/CORE-Bench-Eval/pull/4) was also tested on Flask and Requests with Loom at `f6e538fe`. Fresh searches can vary with the index and the Loom revision.

[`run_loom.py`](run_loom.py) evaluates original L2 and L3 queries against a running [Loom](https://github.com/ClickHouse/loom) server. Use the [benchmark data](#data-setup) and a Git version with `git check-attr --source` (tested with Git 2.43). Set `GITHUB_TOKEN` for the Multi-SWE-bench pull request lookups and `LOOM_API_KEY` if your server requires authentication.

To start [Loom Lite](https://github.com/ClickHouse/loom/blob/f6e538fef6eae07265a846c784784ddaad95ab49/lite/README.md) with local BGE-small-en-v1.5 and the default router, run the following from the evaluation repository.

```bash
git clone https://github.com/ClickHouse/loom.git ../loom
mkdir -p loom-work
export LOOM_CODE_LOCAL_ROOTS="$PWD/loom-work"
(cd ../loom && git checkout f6e538fe && uv sync --frozen && \
  uv pip install "chdb-core==26.12.0" "fastembed>=0.9.1,<0.10" "onnxruntime>=1.23" \
    "pillow==13.0.0" "tokenizers>=0.23.2" && \
  uv run --no-sync loom lite --ephemeral --port 7777 --local-llm off)
```

Wait for Lite to be ready, then use a second terminal in the evaluation repository. Use a fresh output directory. For a short check, add `--repos pallets__flask,psf__requests --limit 1` and select only the two Verified tasks with `--tasks CORE_L2_SWEBenchVerifiedRetrieval,CORE_L3_SWEBenchVerifiedRetrieval`.

```bash
python -m pip install requests pyarrow tree-sitter==0.27.0 tree-sitter-python==0.25.0
python run_loom.py --benchmark CORE_BENCH_LEVEL2 CORE_BENCH_LEVEL3 \
  --work_dir loom-work --base_url http://127.0.0.1:7777 --output_dir results/loom
```

Adding a checkout with `code.repo.add` requires Loom’s [repository job sandbox](https://github.com/ClickHouse/loom/blob/f6e538fef6eae07265a846c784784ddaad95ab49/docs/features/code-index/repositories.md#self-service-repositories). Check `loom doctor` if you get `SANDBOX_UNAVAILABLE`. For repositories already indexed by the operator, pass `--preindexed namespaces.json`. This file maps full base commit hashes to existing namespaces, e.g. `{"7ee9ceb71e868944a46e1ff00b506772a53a4f1d": "cb-flask"}`. The runner leaves these namespaces intact.

1. Resolve each issue’s repository and base commit from the upstream dataset or pull request. Index only that commit and wait for the matching Git head and full embedding coverage.
2. Send the original text to `code.search` with `fresh=true`, `bodies=none`, `top_k=25` and `deadline_ms=60000`. Reuse hits for the same issue and query text across levels.
3. Reconstruct [source chunks](src/core_bench_chunks.py) and match complete texts to each level’s eligible IDs. For each hit in order, sort overlapping chunks in the same file by descending line-range IoU, then ascending start line, end line and ID. Keep the first occurrence of each ID and page until 100 distinct chunks or exhaustion. Never pad a short list.

For three issues the published candidate texts match [different Git trees](run_loom.py) from the upstream base. The runner uses these trees only to recover candidate positions. It records both commits in `loom_run_log.jsonl`. A missing commit or candidate, a stale or mismatched snapshot, a partial response or a timed-out search leg stops the run before it writes prediction files. Score the resulting `<task>_test_<repo>_predictions.json` files with the [official collector](#outputs).

## Leaderboard scoring

The [collector](collect_results/README.md) follows the paper's scoring procedure. Each task has the same weight within a level.

- **L1** uses MTEB 1.38.9 test scores with graded relevance and TREC tie handling. Average the subsets within each task, then average the 11 tasks.
- **L2 and L3** use binary relevance for original and rewritten queries. Average the queries within each repository, then average repositories within each task. L2 has seven tasks and L3 has four.
- **Default ranking** uses the mean of the original L2 and L3 scores for the selected metric. Both levels are required. We sort by the unrounded mean and display percentages to one decimal place.
- **L1–L3 average** is the collector’s Original score across all three levels. **Rewritten** averages rewritten L2 and L3.

We corrected the EmbeddingGemma 2 and CodeNib (Hybrid) rows by rescoring their existing predictions. Earlier versions of the collector gave every query equal weight across each level.

## Outputs

Run the collector and use the **Leaderboard** sheet for percentages. To reproduce the default ranking, average the original L2 and L3 rows for each method before rounding. The **Overall**, **ByTask** and **BySubset** sheets report scores on a 0–1 scale.

```bash
python collect_results/collect_core_bench_results.py \
  --model_dirs results/Qwen3-Embedding-0.6B results/bm25 \
  --benchmarks CORE_BENCH_LEVEL2 CORE_BENCH_LEVEL3 \
  --output_file core_bench_results.xlsx
```

Include only the result directories you ran. Check that each task and repository has predictions for every query.

<details>
<summary>Prediction files and MTEB results</summary>

```text
results/<model>/
  <task>_<subset>[_<split>]_predictions.json
  <model-name>/<revision>/<task>.json
  <model-name>/<revision>/model_meta.json
```

For L1, the collector uses nested MTEB task JSONs when present. It can also rescore flat predictions using the original judgments. Pass `--rescore_l1` to force this path and include L1 in **PerQuery**. For L2 and L3, the collector always reads the flat predictions. See the [collection guide](collect_results/README.md) for input and coverage checks.

</details>

## Share results

[Open an issue](https://github.com/zhangfw123/CORE-Bench-Eval/issues/new) with your method, the levels you evaluated, **NDCG@10** and **Recall@100**, and a link to the run instructions or predictions. For a retrieval system, include the encoder and how you combine or rerank candidates.

<details>
<summary>Repository layout</summary>

```text
CORE-Bench-Eval/
  docs/                     # Interactive leaderboard
  instruction/              # Model-family query instructions
  src/models/               # Dense model backends and MTEB wrappers
  src/tasks/                # CORE-Bench task loaders
  collect_results/          # Prediction-to-Excel aggregation
  scripts/                  # Dense and BM25 benchmark runners
  run_mteb.py               # Dense retrieval entry point
  run_bm25.py               # BM25 entry point
```

</details>

## Citation

[**CORE-Bench: A Comprehensive Benchmark for Code Retrieval in the Era of Agentic Coding**](https://aclanthology.org/2026.emnlp-main.1604/)  
EMNLP 2026 · [PDF](https://aclanthology.org/2026.emnlp-main.1604.pdf) · [BibTeX](https://aclanthology.org/2026.emnlp-main.1604.bib)

```bibtex
@inproceedings{zhang-etal-2026-core,
    title = "{CORE}-Bench: A Comprehensive Benchmark for Code Retrieval in the Era of Agentic Coding",
    author = "Zhang, Fuwei  and
      Zhang, Yanzhao  and
      Li, Mingxin  and
      Long, Dingkun  and
      Hu, Lexiang  and
      Xie, Pengjun  and
      Zhuang, Fuzhen  and
      Zhang, Zhao",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Junyi Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.1604/",
    doi = "10.18653/2026.emnlp-main.1604",
    pages = "36477--36505",
    ISBN = "979-8-89176-459-0"
}
```

## Acknowledgements

CORE-Bench builds on [MTEB](https://github.com/embeddings-benchmark/mteb). We thank the MTEB contributors for the evaluation framework and task interfaces.
