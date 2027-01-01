import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

import run_loom
from run_loom import Loom, locate_chunks, rank_chunks, tree_texts
from src.core_bench_chunks import LIMIT, source_chunks, source_text

VERIFIED = "SWE-bench_Verified"
TASK = "CORE_L2_SWEBenchVerifiedRetrieval"


def test_match_complete_chunks_and_preserve_occurrences():
    definition = "def f():\n    return 'é'"
    files = {"a.py": f"import os\n\n{definition}\n\n{definition}\n", "b.py": f"{definition}\n",
             "c.py": f'"""{definition}"""\n'}
    spans, _ = locate_chunks(files.items(), {"f": definition, "import": "import os"}, VERIFIED)
    assert spans == {"f": [("a.py", 3, 4), ("a.py", 6, 7), ("b.py", 1, 2)], "import": [("a.py", 1, 1)]}
    with pytest.raises(ValueError, match="Could not locate"):
        locate_chunks(files.items(), {"fake": "return 'é'"}, VERIFIED)
    with pytest.raises(ValueError, match="distinct"):
        locate_chunks(files.items(), {"a": definition, "b": definition}, VERIFIED)


def test_crlf_blank_lines_and_inclusive_trailing_newline():
    raw = b"first\r\nsecond\r\n\r\n"
    normalized = source_text(raw)
    assert normalized == "first\nsecond\n\n"
    spans, lines = locate_chunks([("a.md", normalized)], {"a": normalized}, VERIFIED)
    assert spans == {"a": [("a.md", 1, 4)]} and lines == {"a.md": 4}
    assert source_text(b"\xe9\rend") == "é\nend"


def test_unicode_grouping_long_statements_and_multilingual_boundaries():
    text = "import os\nimport sys\n\nπ = 1\n\ndef f():\n    return π\n"
    assert list(source_chunks("a.py", text, dataset=VERIFIED)) == [
        ("import os\nimport sys", 1, 2), ("π = 1", 4, 4), ("def f():\n    return π", 6, 7)]
    assert list(source_chunks("a.py", text, dataset="SWE-bench_Multilingual")) == [
        ("import os\nimport sys\n\nπ = 1\n\n", 1, 6), ("def f():\n    return π\n", 6, 8)]
    line = "é" * (LIMIT - 1) + "\n"
    long = "x" * (LIMIT + 1) + "\n"
    assert list(source_chunks("test.md", line + long + "end", dataset=VERIFIED)) == [
        (line, 1, 2), (long, 2, 3), ("end", 3, 3)]


def test_rank_by_iou_and_dedupe():
    spans = {"c1": [("a.py", 1, 2)], "c2": [("a.py", 3, 4)], "c3": [("a.py", 3, 7)], "c4": [("b.py", 1, 2)]}
    hits = [("a.py", 3, 4), ("a.py", 0, 0), ("c.py", 1, 5)]
    assert rank_chunks(hits, spans, {"a.py": 7}) == ["c2", "c3", "c1"]
    assert rank_chunks(hits, spans, {"a.py": 7}, top_k=1) == ["c2"]
    ties = {"z": [("a", 1, 3)], "b": [("a", 3, 5)], "a": [("a", 3, 5)]}
    assert rank_chunks([("a", 2, 4)], ties, {}) == ["z", "a", "b"]


def test_corpus_revision_is_bound_to_the_upstream_base():
    for (dataset, qid), (base, corpus) in run_loom.CORPUS_TREES.items():
        assert run_loom.corpus_commit(dataset, qid, base) == corpus
        with pytest.raises(ValueError, match="expected base"):
            run_loom.corpus_commit(dataset, qid, corpus)
    assert run_loom.corpus_commit(VERIFIED, "other", "sha") == "sha"


def page(sha="abc", **kwargs):
    return {"as_of": {"commit": sha, "lag_commits": 0},
            "results": [{"path": "a.md", "start_line": 1, "end_line": 1}], **kwargs}


@pytest.mark.parametrize("bad", [
    {"as_of": {}}, {"as_of": {"commit": "other", "lag_commits": 0}},
    {"as_of": {"commit": "abc", "page_commit": "other", "lag_commits": 0}},
    {"as_of": {"commit": "abc", "lag_commits": 1}},
    {"as_of": {"commit": "abc", "lag_commits": 0, "page_stale": True}},
    {"as_of": {"commit": "abc", "lag_commits": 0, "stale": True}},
    {"as_of": {"commit": "abc", "lag_commits": 0, "status": "stale"}},
    {"partial": True}, {"epistemic": "partial"}, {"legs_timed_out": ["dense"]},
    {"next_cursor": "same"}, {"has_more": True}, {"results": None},
])
def test_reject_bad_second_page(bad):
    instance = Loom("http://127.0.0.1", "dev")
    instance.call = Mock(side_effect=[page(next_cursor="same", has_more=True), page(**bad)])
    with pytest.raises(RuntimeError):
        instance.search("ns", "q", expected_sha="abc", enough=lambda hits: False)
    assert instance.call.call_count == 2 and instance.call.call_args.args[1]["cursor"] == "same"


def test_readiness_requires_actual_vectors_and_the_right_head():
    instance = Loom("http://127.0.0.1", "dev")
    status = {"git_head": "abc", "chunks_total": 50001, "counts": {"code_chunks_embeddable": 50000},
              "chunks_embedded": 50000, "embedding_coverage": 1.0, "path_prefixes": [""]}
    instance.call = Mock(side_effect=[dict(status, git_head="wrong"), dict(status, chunks_embedded=0),
                                      dict(status, chunks_embedded=49999), status])
    assert instance.wait_ready("ns", "abc", 5, poll_s=0) == status
    assert instance.call.call_count == 4


@pytest.mark.parametrize("bad", [{"fetch_overdue": True}, {"fast_tier_lag": 1}, {"path_prefixes": ["src/"]}])
def test_reject_filtered_or_stale_index(bad):
    instance = Loom("http://127.0.0.1", "dev")
    instance.call = Mock(return_value={"git_head": "abc", "chunks_total": 1, "chunks_embedded": 1,
                                        "embedding_coverage": 1.0, **bad})
    with pytest.raises(RuntimeError, match="filtered or stale"):
        instance.wait_ready("ns", "abc", 5, poll_s=0)


def test_valid_empty_search():
    instance = Loom("http://127.0.0.1", "dev")
    instance.call = Mock(return_value=page(results=[]))
    hits, meta = instance.search("ns", "q", expected_sha="abc", enough=lambda hits: False)
    assert hits == [] and meta["pages"] == 1
    body = instance.call.call_args.args[1]
    assert body["fresh"] and body["bodies"] == "none" and body["deadline_ms"] == 60000


def test_page_by_distinct_eligible_chunks_not_raw_hits():
    instance = Loom("http://127.0.0.1", "dev")
    repeated = page()["results"] * 100
    instance.call = Mock(side_effect=[page(results=repeated, next_cursor="more"),
                                      page(results=[{"path": "b.md"}], next_cursor="unused")])
    spans = {"a": [("a.md", 1, 1)], "b": [("b.md", 1, 1)]}
    hits, meta = instance.search("ns", "q", expected_sha="abc",
                                 enough=lambda hits: len(rank_chunks(hits, spans, {})) == 2)
    assert meta["pages"] == 2 and len(hits) == 101 and rank_chunks(hits, spans, {}) == ["a", "b"]


def test_upstream_http_errors_propagate(monkeypatch):
    response = Mock()
    response.raise_for_status.side_effect = requests.HTTPError("403")
    monkeypatch.setattr(requests, "get", Mock(return_value=response))
    with pytest.raises(requests.HTTPError):
        run_loom._pull_base("org__repo-123")
    with pytest.raises(requests.HTTPError):
        list(run_loom._parquet_rows("org/data", "test", "cache"))


@pytest.fixture
def release(tmp_path, monkeypatch):
    for level, cid in [(2, "a"), (3, "b")]:
        folder = tmp_path / f"LEVEL-{level}" / VERIFIED / "test"
        folder.mkdir(parents=True)
        for name, data in {
            "queries": {"_id": "q", "text": "query", "filtered_corpus_id": [cid]},
            "qrels": {"query_id": "q", "corpus_id": cid, "score": 1},
            "corpus": {"_id": cid, "text": "original\n"},
        }.items():
            (folder / f"{name}.jsonl").write_text(json.dumps(data) + "\n")
    monkeypatch.setattr(run_loom, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_loom.py", "--work_dir", str(tmp_path), "--output_dir",
                                      str(tmp_path), "--tasks", TASK + "," + TASK.replace("L2", "L3")])
    return tmp_path


@pytest.mark.parametrize("locations", [{}, {"q": {"repo": "org/repo", "base_commit": "bad"}}])
def test_missing_snapshot_stops_before_writing_results(release, monkeypatch, locations):
    monkeypatch.setattr(run_loom, "resolve", lambda *args: locations)
    with pytest.raises(RuntimeError, match="No valid base commit"):
        run_loom.main()
    assert not list(release.glob("*_predictions.json"))


def git(folder, *args):
    return subprocess.check_output(["git", "-c", "user.email=test@example.org", "-c", "user.name=Test",
                                    *args], cwd=folder).decode().strip()


@pytest.fixture
def repository(release, monkeypatch):
    src = release / "source"
    src.mkdir()
    git(src, "init", "-q", "-b", "main")
    (src / "a.md").write_bytes(b"original\r\n")
    (src / "LICENSE").write_text("link target")
    (src / "linked.txt").symlink_to("LICENSE")
    (src / "outside.md").symlink_to("../private.md")
    (release / "private.md").write_text("outside")
    git(src, "-c", "core.autocrlf=false", "add", ".")
    git(src, "commit", "-qm", "base")
    sha = git(src, "rev-parse", "HEAD")
    (src / "a.md").write_text("later\n")
    git(src, "commit", "-qam", "change")
    dest = release / "mirrors" / "org__repo.git"
    git(src, "clone", "-q", "--bare", str(src), str(dest))
    assert dict(tree_texts(dest, sha)) == {"a.md": "original\n", "linked.txt": "link target"}
    monkeypatch.setattr(run_loom, "resolve", lambda *args: {"q": {"repo": "org/repo", "base_commit": sha}})
    return sha


@pytest.mark.parametrize("static,failed", [(False, False), (True, False), (False, True), (True, True)])
def test_runner_pins_snapshot_shares_search_and_cleans_up(release, repository, monkeypatch, static, failed):
    sha = repository
    if static:
        mapping = release / "indexed.json"
        mapping.write_text(json.dumps({sha: "ns"}))
        sys.argv.extend(["--preindexed", str(mapping)])
    calls = []

    def call(self, op, body):
        calls.append(op)
        if op == "code.repo.add":
            assert git(Path(body["repo"]), "rev-parse", "refs/heads/main") == sha
            return {"namespace": "ns"}
        assert body["namespace"] == "ns"
        if op == "code.index_status":
            return {"git_head": sha, "repo": "org/repo", "chunks_total": 3, "chunks_embedded": 3, "embedding_coverage": 1}
        if op == "code.search":
            return page(sha, partial=failed)
        assert op == "code.repo.remove" and body["confirm"] == "ns"

    monkeypatch.setattr(Loom, "call", call)
    if failed:
        with pytest.raises(RuntimeError, match="incomplete search"):
            run_loom.main()
        assert not list(release.glob("*_predictions.json"))
    else:
        run_loom.main()
        for level, cid in [(2, "a"), (3, "b")]:
            name = TASK.replace("L2", f"L{level}") + "_test_test_predictions.json"
            assert json.loads((release / name).read_text()) == {"q": {cid: 100.0}}
    expected = ["code.index_status", "code.search"]
    assert calls == (expected if static else ["code.repo.add", *expected, "code.repo.remove"])
    assert not list((release / "checkouts").glob("*"))


def test_alternate_tree_provides_positions_only(release, repository, monkeypatch):
    base = repository
    alternate = git(release / "source", "rev-parse", "HEAD")
    assert alternate != base
    monkeypatch.setitem(run_loom.CORPUS_TREES, (VERIFIED, "q"), (base, alternate))
    for corpus in release.glob("LEVEL-*/**/corpus.jsonl"):
        corpus.write_text(corpus.read_text().replace("original", "later"))

    def add(self, path, name):
        assert git(path, "rev-parse", "HEAD") == base
        assert git(path, "for-each-ref", "--format=%(refname)") == "refs/heads/main"
        return "ns"

    monkeypatch.setattr(Loom, "add", add)
    monkeypatch.setattr(Loom, "remove", Mock())
    monkeypatch.setattr(Loom, "call", Mock(side_effect=[
        {"git_head": base, "chunks_total": 1, "chunks_embedded": 1, "embedding_coverage": 1.0}, page(base),
    ]))
    run_loom.main()
    records = run_loom.read_jsonl(release / "loom_run_log.jsonl")
    assert len(records) == 2
    assert all(r["commit"] == base and r["corpus_commit"] == alternate and r["predicted"] == 1 for r in records)


def test_mismatched_preindexed_repo_is_left_untouched(release, repository, monkeypatch):
    mapping = release / "indexed.json"
    mapping.write_text(json.dumps({repository: "wrong"}))
    sys.argv.extend(["--preindexed", str(mapping)])
    call = Mock(return_value={"git_head": repository, "repo": "org/other", "chunks_total": 1,
                              "chunks_embedded": 1, "embedding_coverage": 1.0})
    monkeypatch.setattr(Loom, "call", call)
    with pytest.raises(RuntimeError, match="expected repository"):
        run_loom.main()
    call.assert_called_once_with("code.index_status", {"namespace": "wrong", "brief": False})
    assert not list(release.glob("*_predictions.json"))


def test_working_tree_encoding_is_read_from_the_selected_commit(repository, release):
    src = release / "source"
    (src / ".gitattributes").write_text("file.txt working-tree-encoding=windows-1251\n")
    (src / "file.txt").write_bytes("Тест\n".encode("cp1251"))
    git(src, "add", ".gitattributes", "file.txt")
    git(src, "commit", "-qm", "encoding")
    encoded = git(src, "rev-parse", "HEAD")
    (src / ".gitattributes").write_text("")
    git(src, "commit", "-qam", "remove attribute")
    files = dict(tree_texts(src / ".git", encoded))
    assert files["file.txt"] == "Тест\n".encode("cp1251").decode("latin-1")
