"""查询记忆单元测试（直接注入向量，无模型、无网络）。"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lumen.memory import QueryMemory


@pytest.fixture()
def memory(tmp_path, monkeypatch):
    monkeypatch.setenv("LUMEN_DATA_DIR", str(tmp_path))
    return QueryMemory()


RESULTS = [
    {"url": "https://example.com/a", "title": "A", "source": "test", "excerpt": "x", "text": "x"},
    {"url": "https://example.com/b", "title": "B", "source": "test", "excerpt": "y", "text": "y"},
    {"url": "https://example.com/c", "title": "C", "source": "test", "excerpt": "z", "text": "z"},
]  # ≥ 3 条：store 只缓存成功查询（设计 §4.3.6）
VEC_A = np.array([1.0, 0.0, 0.0], dtype=np.float32)
VEC_A_NEAR = np.array([0.99, 0.1, 0.0], dtype=np.float32)  # 与 A 余弦 > 0.99
VEC_B = np.array([0.0, 1.0, 0.0], dtype=np.float32)        # 与 A 正交


class TestExact:
    def test_hit_on_same_query(self, memory):
        memory.store("kubernetes crashloopbackoff 排查", VEC_A, "tech", RESULTS)
        assert memory.lookup_exact("Kubernetes  CrashLoopBackOff  排查") is not None  # 大小写/空白不敏感

    def test_miss_on_different_query(self, memory):
        memory.store("query one", VEC_A, "tech", RESULTS)
        assert memory.lookup_exact("query two") is None

    def test_overwrite_keeps_single_entry(self, memory):
        memory.store("same query", VEC_A, "tech", RESULTS)
        memory.store("same query", VEC_B, "tech", RESULTS)
        assert len(memory._entries) == 1


class TestSemantic:
    def test_near_identical_query_hits(self, memory):
        memory.store("kubernetes pod crashloopbackoff 怎么排查", VEC_A, "tech", RESULTS)
        hit = memory.lookup_semantic(VEC_A_NEAR, "tech")
        assert hit is not None

    def test_different_query_misses(self, memory):
        memory.store("query one", VEC_A, "tech", RESULTS)
        assert memory.lookup_semantic(VEC_B, "tech") is None

    def test_intent_mismatch_blocks_hit(self, memory):
        memory.store("some query", VEC_A, "tech", RESULTS)
        # 相似度足够但意图不同 → 不给错结果（设计 §4.3.6）
        assert memory.lookup_semantic(VEC_A_NEAR, "news") is None


class TestPersistence:
    def test_survives_reload(self, memory, tmp_path):
        memory.store("persistent query", VEC_A, "tech", RESULTS)
        m2 = QueryMemory()  # 同一 data dir，新实例（模拟进程重启）
        assert m2.lookup_exact("persistent query") is not None

    def test_vectors_align_after_overwrite(self, memory):
        # 回归：同 key 覆盖曾把向量索引重置成只剩 1 条
        for i, v in enumerate([VEC_A, VEC_A_NEAR, VEC_B]):
            memory.store(f"query {i}", v, "tech", RESULTS)
        memory.store("query 0", VEC_A, "tech", RESULTS)  # 覆盖第 1 条
        assert memory._vectors.shape[0] == len(memory._entries)
        assert memory.lookup_semantic(VEC_B, "tech") is not None  # query 2 的向量还在

    def test_low_quality_results_not_stored(self, memory):
        memory.store("weak query", VEC_A, "tech", RESULTS[:2])  # < 3 条
        assert len(memory._entries) == 0
