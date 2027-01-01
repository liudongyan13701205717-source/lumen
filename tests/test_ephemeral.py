"""临时索引单元测试（tantivy 本地，无网络）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lumen.index.ephemeral import Doc, EphemeralIndex

DOCS = [
    Doc(url="https://docs.python.org/3/library/asyncio-task.html", title="asyncio tasks",
        text="asyncio.wait_for cancels the inner task when the timeout expires and raises TimeoutError",
        vector=[1.0, 0.0, 0.0]),
    Doc(url="https://docs.rs/tokio/latest/tokio/time/fn.timeout.html", title="tokio timeout",
        text="Rust tokio time timeout returns Elapsed when the deadline passes",
        vector=[0.0, 1.0, 0.0]),
    Doc(url="https://www.sqlite.org/wal.html", title="SQLite WAL",
        text="write-ahead logging checkpoint autocheckpoint pragma",
        vector=[0.0, 0.0, 1.0]),
    Doc(url="https://example.com/unrelated", title="cooking",
        text="french chicken red wine braising recipe", vector=[0.9, 0.1, 0.0]),
]
QUERY_VEC = [1.0, 0.0, 0.0]


def make_index() -> EphemeralIndex:
    idx = EphemeralIndex()
    idx.build(DOCS)
    return idx


class TestBm25:
    def test_ranks_relevant_doc_first(self):
        idx = make_index()
        res = idx.bm25("asyncio timeout cancel", k=3)
        assert res and DOCS[res[0][0]].url == DOCS[0].url

    def test_no_match_returns_empty(self):
        idx = make_index()
        assert idx.bm25("quantum chemistry", k=3) == []


class TestVector:
    def test_cosine_ranks_closest(self):
        idx = make_index()
        res = idx.vector(QUERY_VEC, k=2)
        assert DOCS[res[0][0]].url == DOCS[0].url  # 同方向最接近

    def test_k_limits_results(self):
        idx = make_index()
        assert len(idx.vector(QUERY_VEC, k=2)) == 2


class TestFusion:
    def test_rrf_prefers_docs_in_both_paths(self):
        idx = make_index()
        bm = idx.bm25("asyncio timeout", k=3)
        vc = idx.vector(QUERY_VEC, k=3)
        fused = idx.fuse(bm, vc)
        top_url = DOCS[fused[0][0]].url
        # doc0 同时出现在 BM25 和向量两路 → RRF 应排第一
        assert top_url == DOCS[0].url

    def test_single_path_still_works(self):
        idx = make_index()
        fused = idx.fuse(idx.bm25("sqlite checkpoint", k=3), [])
        assert DOCS[fused[0][0]].url == DOCS[2].url

    def test_search_end_to_end(self):
        idx = make_index()
        res = idx.search("asyncio timeout cancel", QUERY_VEC, k=2)
        assert len(res) == 2 and DOCS[res[0][0]].url == DOCS[0].url
