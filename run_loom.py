"""Run ClickHouse Loom code search on CORE-Bench Level-2 and Level-3.

For each issue the runner indexes the issue's base commit on a running Loom
server or uses an existing namespace. Once the index is built and embedded,
it pages through code.search with the issue text. Each hit is a file
and line range. Eligible chunks in that file are ranked by line-range IoU with
the hit, and the first 100 distinct chunks become the prediction.

Predictions are written as <task>_test_<repo>_predictions.json, one file per task
and repository, for collect_results/collect_core_bench_results.py.
"""
import argparse
import json
import logging
import os
import posixpath
import re
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from src.core_bench_chunks import MAX_BYTES, eligible_path, source_chunks, source_text

logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)
logger = logging.getLogger("run_loom")

_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("CORE_BENCH_DATA_ROOT", os.path.join(os.path.dirname(_ROOT), "data"))

# task name -> (level directory, dataset directory)
TASKS = {
    "CORE_L2_SWEBenchProRetrieval": ("LEVEL-2", "SWE-bench_Pro"),
    "CORE_L2_SWEBenchVerifiedRetrieval": ("LEVEL-2", "SWE-bench_Verified"),
    "CORE_L2_SWEBenchLiveRetrieval": ("LEVEL-2", "SWE-bench-Live"),
    "CORE_L2_SWEBenchPlusPlusRetrieval": ("LEVEL-2", "SWE-Bench-plus-plus"),
    "CORE_L2_SWEBenchPlusRetrieval": ("LEVEL-2", "SWE-bench-plus"),
    "CORE_L2_MultiSWEBenchRetrieval": ("LEVEL-2", "Multi-SWE-bench"),
    "CORE_L2_SWEBenchMultilingualRetrieval": ("LEVEL-2", "SWE-bench_Multilingual"),
    "CORE_L3_SWEBenchProRetrieval": ("LEVEL-3", "SWE-bench_Pro"),
    "CORE_L3_SWEBenchVerifiedRetrieval": ("LEVEL-3", "SWE-bench_Verified"),
    "CORE_L3_MultiSWEBenchRetrieval": ("LEVEL-3", "Multi-SWE-bench"),
    "CORE_L3_SWEBenchMultilingualRetrieval": ("LEVEL-3", "SWE-bench_Multilingual"),
}
BENCHMARKS = {
    "CORE_BENCH_LEVEL2": [t for t in TASKS if t.startswith("CORE_L2_")],
    "CORE_BENCH_LEVEL3": [t for t in TASKS if t.startswith("CORE_L3_")],
}

# Where each dataset's repository and base commit come from (Hugging Face parquet splits).
# Multi-SWE-bench has no parquet export; its base commit is the pull request's base.sha.
UPSTREAM = {
    "SWE-bench_Pro": [("ScaleAI/SWE-bench_Pro", "test")],
    "SWE-bench_Verified": [("princeton-nlp/SWE-bench_Verified", "test")],
    "SWE-bench-Live": [("SWE-bench-Live/SWE-bench-Live", "full")],
    "SWE-Bench-plus-plus": [("TuringEnterprises/SWE-Bench-plus-plus", "test")],
    "SWE-bench-plus": [("princeton-nlp/SWE-bench", "test"), ("princeton-nlp/SWE-bench", "dev")],
    "SWE-bench_Multilingual": [("SWE-bench/SWE-bench_Multilingual", "test")],
    "Multi-SWE-bench": [],
}

TOP_K = 100
PAGE_SIZE = 25


# ── Issue -> (repository, base commit) ──────────────────────────────────────

def _strip_version(instance_id):
    # SWE-bench Pro ids end in a version tag (-vnan, -v5e1...) that CORE-Bench drops.
    m = re.match(r"^(instance_.+-[0-9a-f]{40})(-v\w+)?$", instance_id)
    return m.group(1) if m else instance_id


def _parquet_rows(dataset, split, cache_dir):
    import pyarrow.parquet as pq

    response = requests.get(
        "https://datasets-server.huggingface.co/parquet", params={"dataset": dataset}, timeout=60
    )
    response.raise_for_status()
    listing = response.json()
    for f in listing.get("parquet_files", []):
        if f["split"] != split or f["config"] != "default":
            continue
        local = Path(cache_dir) / dataset.replace("/", "__") / split / Path(f["filename"]).name
        if not local.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            with requests.get(f["url"], stream=True, timeout=600) as r:
                r.raise_for_status()
                partial = local.with_suffix(".part")
                with partial.open("wb") as out:
                    for block in r.iter_content(1 << 20):
                        out.write(block)
                partial.replace(local)
        yield from pq.read_table(local, columns=["instance_id", "repo", "base_commit"]).to_pylist()


def _pull_base(instance_id):
    m = re.fullmatch(r"([\w.-]+?)__([\w.-]+)-(\d+)", instance_id)
    if not m:
        return None
    owner, name, number = m.groups()
    headers = {"Accept": "application/vnd.github+json"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    r = requests.get(f"https://api.github.com/repos/{owner}/{name}/pulls/{number}", headers=headers, timeout=60)
    r.raise_for_status()
    pull = r.json()
    return {"repo": pull["base"]["repo"]["full_name"], "base_commit": pull["base"]["sha"]}


def resolve(dataset_dir, instance_ids, cache_dir):
    """{instance_id: {"repo": "owner/name", "base_commit": sha}}, cached on disk."""
    cache = Path(cache_dir) / f"instances_{dataset_dir}.json"
    known = json.loads(cache.read_text()) if cache.exists() else {}
    missing = [i for i in instance_ids if i not in known]
    if missing and UPSTREAM[dataset_dir]:
        wanted = {_strip_version(i): i for i in missing}
        for dataset, split in UPSTREAM[dataset_dir]:
            for row in _parquet_rows(dataset, split, cache_dir):
                key = _strip_version(row["instance_id"])
                if key in wanted:
                    known[wanted[key]] = {"repo": row["repo"], "base_commit": row["base_commit"]}
    elif missing:
        for i in missing:
            found = _pull_base(i)
            if found:
                known[i] = found
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(known, indent=1, sort_keys=True))
    return known


# ── Git ─────────────────────────────────────────────────────────────────────

def _git(*args, cwd=None, input_bytes=None):
    return subprocess.run(["git", *args], cwd=cwd, input=input_bytes, capture_output=True, check=True).stdout


def mirror(repo, work_dir):
    path = Path(work_dir) / "mirrors" / (repo.replace("/", "__") + ".git")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _git("clone", "-q", "--bare", f"https://github.com/{repo}.git", str(path))
    return path


def ensure_commit(mirror_dir, sha):
    try:
        _git("cat-file", "-e", f"{sha}^{{commit}}", cwd=mirror_dir)
    except subprocess.CalledProcessError:
        _git("fetch", "-q", "origin", sha, cwd=mirror_dir)


def checkout_at(mirror_dir, sha, dest):
    """Expose only the base branch, with its history, to the indexer."""
    _git("update-ref", "refs/heads/core-bench", sha, cwd=mirror_dir)
    _git("clone", "-q", "--bare", "--local", "--single-branch", "--no-tags",
         "--branch", "core-bench", str(mirror_dir), str(dest))
    _git("branch", "-m", "core-bench", "main", cwd=dest)
    if _git("rev-parse", "HEAD", cwd=dest).decode().strip() != sha:
        raise RuntimeError(f"Checkout does not point to {sha}")


# These three released candidate sets match different public source trees.
# The alternate trees supply line numbers only. Never index or query them.
CORPUS_TREES = {
    ("SWE-bench_Verified", "scikit-learn__scikit-learn-10297"): (
        "b90661d6a46aa3619d3eec94d5281f5888add501", "61e6f502956d6e49bfab342d7a5b8d8eab45a2ad"
    ),
    ("SWE-bench-Live", "networkx__networkx-8184"): (
        "36e8a1ee85ca0ab4195a486451ca7d72153e2e00", "d3eb7b5abf7e9c5af5c3304977597a47234c2ae6"
    ),
    ("SWE-bench-Live", "sdv-dev__SDV-2634"): (
        "667009ab8a6553435ba09712e1d94f08d7cf2726", "47f915bf4db31a8f37833129e9f6ad71a5ea627b"
    ),
}


def corpus_commit(dataset, qid, sha):
    base, corpus = CORPUS_TREES.get((dataset, qid), (sha, sha))
    if sha != base:
        raise ValueError(f"{dataset}/{qid}: expected base commit {base}, got {sha}")
    return corpus


def _read_blobs(git_dir, entries):
    # Batch by byte count as well as file count. Large trees need not fit in RAM.
    batch, size = [], 0
    for path, oid, length in entries:
        if batch and (len(batch) >= 4096 or size + length > 16 * 1024 * 1024):
            yield from _batch(git_dir, batch)
            batch, size = [], 0
        batch.append((path, oid))
        size += length
    if batch:
        yield from _batch(git_dir, batch)


def _batch(git_dir, entries):
    data = _git("cat-file", "--batch", cwd=git_dir, input_bytes=b"".join(oid + b"\n" for _, oid in entries))
    pos = 0
    for path, oid in entries:
        start = data.index(b"\n", pos) + 1
        found, kind, size = data[pos:start].split()
        end = start + int(size)
        if found != oid or kind != b"blob" or data[end:end+1] != b"\n":
            raise ValueError(f"Invalid Git object for {path}")
        yield path, data[start:end]
        pos = end + 1


def tree_texts(git_dir, sha):
    """Read corpus files without running checkout filters or following links on the host."""
    listing = _git("ls-tree", "-rlz", sha, cwd=git_dir)
    blobs, links = {}, []
    for entry in listing.split(b"\0"):
        if not entry:
            continue
        info, name = entry.split(b"\t", 1)
        mode, kind, oid, size = info.split()
        if kind != b"blob":
            continue
        path = os.fsdecode(name)
        if mode == b"120000":
            links.append((path, oid, int(size)))
        else:
            blobs[path] = (oid, int(size))

    for path, raw in _read_blobs(git_dir, links):
        target = posixpath.normpath(posixpath.join(posixpath.dirname(path), os.fsdecode(raw)))
        if target in blobs:
            blobs[path] = blobs[target]

    entries = [
        (path, oid, size) for path, (oid, size) in blobs.items()
        if eligible_path(path) and (size < MAX_BYTES or posixpath.basename(path) == "Dockerfile")
    ]
    encodings = {}
    if entries and any(posixpath.basename(path) == ".gitattributes" for path in blobs):
        attrs = _git("--git-dir=.", "check-attr", "--source=" + sha, "-z", "--stdin", "working-tree-encoding",
                     cwd=git_dir, input_bytes=b"".join(os.fsencode(p) + b"\0" for p, _, _ in entries))
        values = iter(attrs.split(b"\0")[:-1])
        for path, _, codec in zip(values, values, values, strict=True):
            if codec not in (b"unspecified", b"unset"):
                encodings[os.fsdecode(path)] = codec.decode("ascii")
    for path, raw in _read_blobs(git_dir, entries):
        if path in encodings:
            raw = raw.decode("utf-8").encode(encodings[path])
        yield path, source_text(raw)


def locate_chunks(files, eligible, dataset):
    """Match complete source chunks, including repeated occurrences, to released IDs."""
    by_text = {text: cid for cid, text in eligible.items()}
    if not eligible or len(by_text) != len(eligible):
        raise ValueError("Expected a nonempty set of distinct candidate texts")
    spans = {cid: [] for cid in eligible}
    file_lines = {}
    for path, text in files:
        file_lines[path] = text.count("\n") + 1
        for piece, first, last in source_chunks(path, text, dataset=dataset):
            cid = by_text.get(piece)
            if cid is not None:
                spans[cid].append((path, first, last))
    missing = sum(not positions for positions in spans.values())
    if missing:
        raise ValueError(f"Could not locate {missing} of {len(eligible)} eligible chunks")
    return spans, file_lines


def rank_chunks(hits, chunk_spans, file_lines, top_k=TOP_K):
    """Hits in rank order -> eligible chunk ids. For each hit, overlapping chunks in the same
    file are taken by descending line-range IoU; each chunk counts once."""
    by_path = {}
    for cid, spans in chunk_spans.items():
        for path, first, last in spans:
            by_path.setdefault(path, []).append((cid, first, last))
    ranked, seen = [], set()
    for path, start, end in hits:
        if start <= 0 or end < start:  # a whole-file unit
            start, end = 1, file_lines.get(path, 1)
        scored = []
        for cid, first, last in by_path.get(path, []):
            inter = min(end, last) - max(start, first) + 1
            if inter > 0 and cid not in seen:
                union = max(end, last) - min(start, first) + 1
                scored.append((-inter / union, first, last, cid))
        for _, _, _, cid in sorted(scored):
            if cid not in seen:
                seen.add(cid)
                ranked.append(cid)
        if len(ranked) >= top_k:
            break
    return ranked[:top_k]


# ── Loom ────────────────────────────────────────────────────────────────────

class Loom:
    def __init__(self, base_url, org, token=""):
        self.base_url = base_url.rstrip("/")
        self.org = org
        self.session = requests.Session()
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    def call(self, op, body, timeout=300):
        for attempt in range(3):
            try:
                r = self.session.post(f"{self.base_url}/v1/{op}", json={"org": self.org, **body}, timeout=timeout)
                break
            except requests.ConnectionError:  # a keep-alive connection the server just closed
                if attempt == 2:
                    raise
                time.sleep(1)
        if r.status_code >= 400:
            raise RuntimeError(f"{op}: HTTP {r.status_code}: {r.text[:500]}")
        return r.json()

    def add(self, path, name):
        return self.call("code.repo.add", {"repo": str(path), "branch": "main", "name": name})["namespace"]

    def wait_ready(self, namespace, sha, timeout_s, poll_s=3.0):
        """Block until the fast tier has indexed sha and every embeddable chunk has a vector."""
        deadline = time.monotonic() + timeout_s
        status = {}
        while time.monotonic() < deadline:
            status = self.call("code.index_status", {"namespace": namespace, "brief": False})
            # The server rounds coverage to four decimals and may report 1.0
            # when counts are unavailable. Verify the vector count as well.
            total = int(status.get("chunks_total") or 0)
            embeddable = int((status.get("counts") or {}).get("code_chunks_embeddable", total))
            if (
                status.get("git_head") == sha
                and total > 0 and embeddable > 0
                and int(status.get("chunks_embedded") or 0) == embeddable
                and float(status.get("embedding_coverage") or 0) == 1.0
            ):
                prefixes = status.get("path_prefixes") or []
                if (prefixes and "" not in prefixes) or status.get("fetch_overdue") or status.get("fast_tier_lag", 0):
                    raise RuntimeError(f"{namespace}: filtered or stale index at {sha}")
                return status
            time.sleep(poll_s)
        raise TimeoutError(
            f"{namespace} not ready after {timeout_s}s: git_head={status.get('git_head')!r} "
            f"chunks={status.get('chunks_embedded')}/{status.get('chunks_total')}"
        )

    def search(self, namespace, query, *, expected_sha, enough):
        """Page until enough distinct eligible chunks have been found or the pool ends."""
        body = {"namespace": namespace, "query": query, "top_k": PAGE_SIZE, "fresh": True,
                "bodies": "none", "deadline_ms": 60000}
        cursors = set()
        hits, meta, cursor = [], {"pages": 0, "legs_timed_out": [], "partial": False}, ""
        while True:
            page = self.call("code.search", {**body, "cursor": cursor} if cursor else body)
            meta["pages"] += 1
            meta.setdefault("route", page.get("route"))
            meta["partial"] |= bool(page.get("partial"))
            meta["legs_timed_out"] += page.get("legs_timed_out") or []
            if meta["partial"] or meta["legs_timed_out"] or page.get("epistemic") == "partial":
                raise RuntimeError(f"{namespace}: incomplete search on page {meta['pages']}: {meta}")
            stamp = page.get("as_of") or {}
            if (
                stamp.get("commit") != expected_sha
                or stamp.get("page_commit", expected_sha) != expected_sha
                or stamp.get("lag_commits") != 0
                or stamp.get("status", "fresh") != "fresh"
                or stamp.get("stale") or stamp.get("page_stale")
            ):
                raise RuntimeError(f"{namespace}: wrong or stale snapshot on page {meta['pages']}: {stamp}")
            results = page.get("results")
            cursor = page.get("next_cursor") or ""
            if not isinstance(results, list) or (cursor and not results):
                raise RuntimeError(f"{namespace}: invalid results on page {meta['pages']}")
            if page.get("has_more", bool(cursor)) != bool(cursor):
                raise RuntimeError(f"{namespace}: inconsistent pagination on page {meta['pages']}")
            if cursor in cursors:
                raise RuntimeError(f"{namespace}: repeated code.search cursor on page {meta['pages']}")
            hits.extend((u["path"], int(u.get("start_line") or 0), int(u.get("end_line") or 0)) for u in results)
            if not cursor or enough(hits):
                meta["has_more"] = bool(cursor)
                return hits, meta
            cursors.add(cursor)

    def remove(self, namespace):
        self.call("code.repo.remove", {"namespace": namespace, "confirm": namespace})


# ── Run ─────────────────────────────────────────────────────────────────────

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_split(repo_path):
    qrels = {str(r["query_id"]) for r in read_jsonl(repo_path / "qrels.jsonl")}
    queries = [q for q in read_jsonl(repo_path / "queries.jsonl") if str(q["_id"]) in qrels]
    return queries


def corpus_texts(repo_path, ids):
    ids = set(ids)
    with open(repo_path / "corpus.jsonl", encoding="utf-8") as f:
        return {d["_id"]: d["text"] for d in map(json.loads, f) if d["_id"] in ids}


@contextmanager
def snapshot(loom, origin, work, sha, preindexed):
    if preindexed is not None:
        yield preindexed[sha]
        return
    # A removed namespace may still be erasing when another run starts.
    name = "cb-" + os.urandom(8).hex()
    parent = work / "checkouts"
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as directory:
        dest = Path(directory) / f"{name}.git"
        checkout_at(origin, sha, dest)
        namespace = loom.add(dest, name)
        try:
            yield namespace
        finally:
            loom.remove(namespace)


def run_issue(loom, work, key, items, location, preindexed, timeout, predictions, log):
    dataset, qid = key
    repo, sha = location["repo"], location["base_commit"]
    mapping_sha = corpus_commit(dataset, qid, sha)
    started = time.monotonic()
    origin = mirror(repo, work)
    ensure_commit(origin, sha)
    if mapping_sha != sha:
        ensure_commit(origin, mapping_sha)
    with snapshot(loom, origin, work, sha, preindexed) as namespace:
        status = loom.wait_ready(namespace, sha, timeout)
        if preindexed is not None and (status.get("repo") or "").lower() != repo.lower():
            raise RuntimeError(f"{namespace}: expected repository {repo}, got {status.get('repo')}")
        indexed_s = time.monotonic() - started
        searched = {}
        for task, repo_path, q in items:
            ids = q["filtered_corpus_id"]
            eligible = corpus_texts(repo_path, ids)
            if not ids or len(eligible) != len(ids):
                raise ValueError(f"{task}/{qid}: invalid candidate IDs or missing corpus entries")
            spans, lines = locate_chunks(tree_texts(origin, mapping_sha), eligible, dataset)
            target = min(TOP_K, len(ids))
            if q["text"] not in searched:
                searched[q["text"]] = loom.search(
                    namespace, q["text"], expected_sha=sha,
                    enough=lambda hits: len(rank_chunks(hits, spans, lines)) >= target,
                )
            hits, meta = searched[q["text"]]
            ranked = rank_chunks(hits, spans, lines)
            if len(ranked) < target and meta["has_more"]:
                raise RuntimeError(f"{task}/{qid}: the shared search did not cover this candidate set")
            predictions.setdefault((task, repo_path.name), {})[qid] = {
                cid: float(TOP_K - i) for i, cid in enumerate(ranked)
            }
            log.write(json.dumps({
                "task": task, "repo": repo_path.name, "query_id": qid, "commit": sha,
                "corpus_commit": mapping_sha, "chunks_total": status.get("chunks_total"),
                "indexed_s": round(indexed_s, 1), "eligible": len(ids), "located": len(spans),
                "hits": len(hits), "predicted": len(ranked), **meta,
            }) + "\n")
            log.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--benchmark", nargs="+", default=["CORE_BENCH_LEVEL2", "CORE_BENCH_LEVEL3"], choices=sorted(BENCHMARKS))
    p.add_argument("--tasks", default=None, help="',' separated task names instead of --benchmark")
    p.add_argument("--output_dir", default="results/loom")
    p.add_argument("--work_dir", required=True, help="directory under the server's LOOM_CODE_LOCAL_ROOTS")
    p.add_argument("--preindexed", type=Path, help="JSON map from base SHA to an existing Loom namespace")
    p.add_argument("--base_url", default="http://127.0.0.1:7777")
    p.add_argument("--org", default="dev")
    p.add_argument("--ready_timeout", type=int, default=7200)
    p.add_argument("--limit", type=int, default=0, help="queries per repository, 0 = all (for a smoke run)")
    p.add_argument("--repos", default=None, help="',' separated repository directories to run")
    args = p.parse_args()

    tasks = args.tasks.split(",") if args.tasks else [t for b in args.benchmark for t in BENCHMARKS[b]]
    if set(tasks) - TASKS.keys():
        p.error(f"Unknown task(s): {sorted(set(tasks) - TASKS.keys())}")
    if args.limit < 0:
        p.error("--limit must be nonnegative")
    work = Path(args.work_dir).resolve()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    loom = Loom(args.base_url, args.org, os.environ.get("LOOM_API_KEY", ""))
    only = set(args.repos.split(",")) if args.repos else None

    # Level 3 issues are a subset of Level 2 ones: index each issue once, search once per
    # distinct query text, and map the same hits onto each level's eligible chunks.
    jobs = {}  # (dataset, instance) -> [(task, repo_dir, query)]
    for task in tasks:
        level, dataset = TASKS[task]
        for repo_path in sorted((Path(DATA_ROOT) / level / dataset).iterdir()):
            if not repo_path.is_dir() or (only and repo_path.name not in only):
                continue
            queries = load_split(repo_path)
            if args.limit:
                queries = queries[: args.limit]
            for q in queries:
                jobs.setdefault((dataset, str(q["_id"])), []).append((task, repo_path, q))
    by_dataset = {}
    for dataset, qid in jobs:
        by_dataset.setdefault(dataset, []).append(qid)
    where = {}
    for dataset, qids in by_dataset.items():
        found = resolve(dataset, qids, work / "cache")
        where.update({(dataset, q): found[q] for q in qids if q in found})

    if not jobs:
        p.error("No matching queries")
    preindexed = json.loads(args.preindexed.read_text()) if args.preindexed else None
    for key in jobs:
        location = where.get(key) or {}
        sha = location.get("base_commit") or ""
        if not re.fullmatch(r"[0-9a-f]{40}", sha) or not re.fullmatch(
            r"[\w.-]+/[\w.-]+", location.get("repo") or ""
        ):
            raise RuntimeError(f"No valid base commit or repository for {key}. Check upstream data and retry.")
        if args.preindexed and (
            not isinstance(preindexed, dict) or not isinstance(preindexed.get(sha), str) or not preindexed[sha].strip()
        ):
            raise RuntimeError(f"No preindexed namespace for {key} at {sha}")

    predictions = {}  # (task, repo_dir) -> {qid: {chunk: score}}
    with open(out_dir / "loom_run_log.jsonl", "w", encoding="utf-8") as log:
        for n, (key, items) in enumerate(sorted(jobs.items()), 1):
            run_issue(loom, work, key, items, where[key], preindexed, args.ready_timeout, predictions, log)
            logger.info(f"[{n}/{len(jobs)}] {key[1]}: {len(items)} prediction(s)")

    for (task, repo_dir), preds in predictions.items():
        with open(out_dir / f"{task}_test_{repo_dir}_predictions.json", "w") as f:
            json.dump(preds, f)
    logger.info(f"Wrote {len(predictions)} prediction files to {out_dir}")


if __name__ == "__main__":
    main()
