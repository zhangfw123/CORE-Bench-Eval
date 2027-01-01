"""Run ClickHouse Loom code search on CORE-Bench Level-2 and Level-3.

For each issue the runner checks out the repository at the issue's base commit,
adds it to a running Loom server by path, waits until the index is built and
embedded, and pages through code.search with the issue text. Each hit is a file
and line range. Eligible chunks in that file are ranked by line-range IoU with
the hit, and the first 100 distinct chunks become the prediction.

Predictions are written as <task>_test_<repo>_predictions.json, one file per task
and repository, for collect_results/collect_core_bench_results.py.
"""
import argparse
import bisect
import hashlib
import json
import logging
import os
import re
import subprocess
import time
from pathlib import Path

import requests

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

    listing = requests.get(
        "https://datasets-server.huggingface.co/parquet", params={"dataset": dataset}, timeout=60
    ).json()
    for f in listing.get("parquet_files", []):
        if f["split"] != split or f["config"] != "default":
            continue
        local = Path(cache_dir) / dataset.replace("/", "__") / split / f["filename"]
        if not local.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            with requests.get(f["url"], stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(local, "wb") as out:
                    for block in r.iter_content(1 << 20):
                        out.write(block)
        yield from pq.read_table(local, columns=["instance_id", "repo", "base_commit"]).to_pylist()


def _pull_base(instance_id):
    m = re.match(r"^(.+?)__(.+)-(\d+)$", instance_id)
    if not m:
        return None
    owner, name, number = m.groups()
    headers = {"Accept": "application/vnd.github+json"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    r = requests.get(f"https://api.github.com/repos/{owner}/{name}/pulls/{number}", headers=headers, timeout=60)
    if r.status_code != 200:
        logger.warning(f"{instance_id}: GitHub answered {r.status_code}")
        return None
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


def checkout_at(mirror_dir, sha, dest):
    """A bare repository whose main branch is exactly sha, so Loom sees nothing newer."""
    try:
        _git("cat-file", "-e", f"{sha}^{{commit}}", cwd=mirror_dir)
    except subprocess.CalledProcessError:
        _git("fetch", "-q", "origin", sha, cwd=mirror_dir)
    _git("update-ref", "refs/heads/core-bench", sha, cwd=mirror_dir)
    _git("clone", "-q", "--bare", "--local", "--single-branch", "--no-tags",
         "--branch", "core-bench", str(mirror_dir), str(dest))
    _git("branch", "-m", "core-bench", "main", cwd=dest)
    _git("symbolic-ref", "HEAD", "refs/heads/main", cwd=dest)


def tree_texts(git_dir, sha):
    """{path: text} for every UTF-8 file at sha."""
    listing = _git("ls-tree", "-r", "-z", sha, cwd=git_dir).split(b"\0")
    entries = []
    for item in listing:
        if not item:
            continue
        meta, path = item.split(b"\t", 1)
        mode, kind, oid = meta.split()
        if kind == b"blob" and mode != b"120000":
            entries.append((path.decode("utf-8", "surrogateescape"), oid.decode()))
    out = _git("cat-file", "--batch", cwd=git_dir, input_bytes="".join(o + "\n" for _, o in entries).encode())
    texts, pos = {}, 0
    for path, _ in entries:
        header_end = out.index(b"\n", pos)
        size = int(out[pos:header_end].split()[2])
        body = out[header_end + 1 : header_end + 1 + size]
        pos = header_end + 1 + size + 1
        try:
            texts[path] = body.decode("utf-8")
        except UnicodeDecodeError:
            pass
    return texts


# ── Chunk locations and hit mapping ─────────────────────────────────────────

class ChunkLocator:
    """Finds where a corpus chunk's text sits in the tree: [(path, first line, last line)]."""

    def __init__(self, texts):
        self.texts = texts
        self.starts = {}  # path -> character offset of each line
        self.lines = {}  # line text -> [(path, line index)]
        for path, text in texts.items():
            offsets = [0] + [i + 1 for i, c in enumerate(text) if c == "\n"]
            self.starts[path] = offsets
            for n, line in enumerate(text.split("\n")):
                if line.strip():
                    self.lines.setdefault(line, []).append((path, n))

    def _span(self, path, offset, text):
        offsets = self.starts[path]
        first = bisect.bisect_right(offsets, offset)
        last = bisect.bisect_right(offsets, offset + max(len(text.rstrip("\n")), 1) - 1)
        return (path, first, last)

    def locate(self, text):
        parts = text.split("\n")
        # A whole line of the chunk (not its first, which may start mid-line), the rarest one.
        inner = [(n, p) for n, p in enumerate(parts[1:-1] if len(parts) > 2 else parts[1:], 1) if p.strip()]
        inner = [(n, p) for n, p in inner if p in self.lines]
        if not inner:
            return [
                self._span(path, m.start(), text)
                for path, body in self.texts.items()
                for m in re.finditer(re.escape(text), body)
            ]
        n, line = min(inner[:8], key=lambda x: len(self.lines[x[1]]))
        lead = len("\n".join(parts[:n])) + 1
        found = []
        for path, line_no in self.lines[line]:
            start = self.starts[path][line_no] - lead
            if start >= 0 and self.texts[path].startswith(text, start):
                found.append(self._span(path, start, text))
        return found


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
                scored.append((-inter / union, first, cid))
        for _, _, cid in sorted(scored):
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
            if (
                status.get("git_head") == sha
                and int(status.get("chunks_total") or 0) > 0
                and float(status.get("embedding_coverage") or 0.0) >= 1.0
            ):
                return status
            time.sleep(poll_s)
        raise TimeoutError(
            f"{namespace} not ready after {timeout_s}s: git_head={status.get('git_head')!r} "
            f"chunks={status.get('chunks_embedded')}/{status.get('chunks_total')}"
        )

    def search(self, namespace, query, want):
        """Pages of code.search until want units or the pool ends: [(path, start, end)], meta."""
        body = {"namespace": namespace, "query": query, "top_k": PAGE_SIZE, "fresh": True}
        hits, meta, cursor = [], {"pages": 0, "legs_timed_out": [], "partial": False}, ""
        while True:
            page = self.call("code.search", {**body, "cursor": cursor} if cursor else body)
            meta["pages"] += 1
            meta.setdefault("route", page.get("route"))
            meta["partial"] |= bool(page.get("partial"))
            meta["legs_timed_out"] += page.get("legs_timed_out") or []
            hits += [(u["path"], int(u.get("start_line") or 0), int(u.get("end_line") or 0)) for u in page.get("results") or []]
            cursor = page.get("next_cursor") or ""
            if len(hits) >= want or not cursor:
                return hits, meta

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


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--benchmark", nargs="+", default=["CORE_BENCH_LEVEL2", "CORE_BENCH_LEVEL3"], choices=sorted(BENCHMARKS))
    p.add_argument("--tasks", default=None, help="',' separated task names instead of --benchmark")
    p.add_argument("--output_dir", default="results/loom")
    p.add_argument("--work_dir", required=True, help="directory under the server's LOOM_CODE_LOCAL_ROOTS")
    p.add_argument("--base_url", default="http://127.0.0.1:7777")
    p.add_argument("--org", default="dev")
    p.add_argument("--ready_timeout", type=int, default=7200)
    p.add_argument("--limit", type=int, default=0, help="queries per repository, 0 = all (for a smoke run)")
    p.add_argument("--repos", default=None, help="',' separated repository directories to run")
    args = p.parse_args()

    tasks = args.tasks.split(",") if args.tasks else [t for b in args.benchmark for t in BENCHMARKS[b]]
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

    run_id = os.urandom(4).hex()
    predictions = {}  # (task, repo_dir) -> {qid: {chunk: score}}
    log = open(out_dir / "loom_run_log.jsonl", "a")
    for n, (key, items) in enumerate(sorted(jobs.items()), 1):
        dataset, qid = key
        for task, repo_path, _ in items:
            predictions.setdefault((task, repo_path.name), {})[qid] = {}
        if key not in where:
            logger.warning(f"{qid}: no base commit found, empty prediction")
            continue
        repo, sha = where[key]["repo"], where[key]["base_commit"]
        # unique per run: a namespace removed by an earlier run may still be erasing
        name = "cb-" + hashlib.sha1(f"{run_id}/{dataset}/{qid}".encode()).hexdigest()[:16]
        dest = work / "checkouts" / f"{name}.git"
        started = time.monotonic()
        subprocess.run(["rm", "-rf", str(dest)], check=True)
        checkout_at(mirror(repo, work), sha, dest)
        namespace = loom.add(dest, name)
        try:
            status = loom.wait_ready(namespace, sha, args.ready_timeout)
            indexed_s = time.monotonic() - started
            texts = tree_texts(dest, sha)
            locator = ChunkLocator(texts)
            file_lines = {p: len(o) for p, o in locator.starts.items()}
            searched = {}
            for task, repo_path, q in items:
                if q["text"] not in searched:
                    searched[q["text"]] = loom.search(namespace, q["text"], TOP_K)
                hits, meta = searched[q["text"]]
                elig = corpus_texts(repo_path, q.get("filtered_corpus_id", []))
                spans = {cid: locator.locate(t) for cid, t in elig.items()}
                ranked = rank_chunks(hits, spans, file_lines)
                predictions[(task, repo_path.name)][qid] = {cid: float(TOP_K - i) for i, cid in enumerate(ranked)}
                log.write(json.dumps({
                    "task": task, "repo": repo_path.name, "query_id": qid, "commit": sha,
                    "chunks_total": status.get("chunks_total"), "indexed_s": round(indexed_s, 1),
                    "eligible": len(elig), "located": sum(1 for s in spans.values() if s),
                    "hits": len(hits), "predicted": len(ranked), **meta,
                }) + "\n")
                log.flush()
            logger.info(f"[{n}/{len(jobs)}] {qid}: indexed in {indexed_s:.0f}s, {len(items)} prediction(s)")
        finally:
            loom.remove(namespace)
            subprocess.run(["rm", "-rf", str(dest)], check=True)

    for (task, repo_dir), preds in predictions.items():
        with open(out_dir / f"{task}_test_{repo_dir}_predictions.json", "w") as f:
            json.dump(preds, f)
    logger.info(f"Wrote {len(predictions)} prediction files to {out_dir}")


if __name__ == "__main__":
    main()
