from run_loom import ChunkLocator, rank_chunks


TEXTS = {
    "a.py": "import os\n\ndef f():\n    return 1\n\ndef g():\n    return 2\n",
    "b.py": "def f():\n    return 1\n",
}


def test_locate_whole_and_partial_lines():
    loc = ChunkLocator(TEXTS)
    assert loc.locate("def g():\n    return 2\n") == [("a.py", 6, 7)]
    # starts mid-line, found in both files
    assert sorted(loc.locate("f():\n    return 1\n")) == [("a.py", 3, 4), ("b.py", 1, 2)]
    # single line, no inner line to anchor on
    assert loc.locate("import os") == [("a.py", 1, 1)]


def test_rank_by_iou_and_dedupe():
    spans = {"c1": [("a.py", 1, 2)], "c2": [("a.py", 3, 4)], "c3": [("a.py", 3, 7)], "c4": [("b.py", 1, 2)]}
    hits = [("a.py", 3, 4), ("a.py", 0, 0), ("c.py", 1, 5)]
    assert rank_chunks(hits, spans, {"a.py": 7}) == ["c2", "c3", "c1"]
    assert rank_chunks(hits, spans, {"a.py": 7}, top_k=1) == ["c2"]
