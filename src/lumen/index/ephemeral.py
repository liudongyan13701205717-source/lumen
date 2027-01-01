"""Lumen 临时索引：Tantivy BM25（词面路）+ 向量（语义路）→ RRF 融合。

这是"查询时检索"的临时索引层（设计 §4.3.4）：
- 词面路：Tantivy RamDirectory 内存 BM25（实测 1000 篇 10.8 ms）
- 语义路：Qwen3-Embedding-0.6B（外部注入向量，本模块不依赖模型）
- 融合：RRF (k=60)

本模块只负责索引与打分，不负责召回、抓取、嵌入模型调用。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import tantivy

RRF_K = 60


@dataclass
class Doc:
    """一篇候选文档。"""
    url: str
    title: str = ""
    text: str = ""
    # 向量由调用方注入（可选）
    vector: Sequence[float] | None = None
    # 元数据（权威度、新鲜度等，可选）
    meta: dict = field(default_factory=dict)


def _tokenize_zh(text: str) -> str:
    """Tantivy 的默认分词器按空格切分；中文需要预切分。

    简单做法：中文字符之间插入空格，让 BM25 能按字匹配。
    这是 P0 的权宜之计（真正的中文分词在 P1 用 jieba 或 ICU 替代）。
    """
    out = []
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            out.append(" " + ch + " ")
        else:
            out.append(ch)
    return "".join(out)


class EphemeralIndex:
    """查询时临时索引：建一次，用完丢。"""

    def __init__(self) -> None:
        self._schema = None
        self._index = None
        self._searcher = None
        self._docs: list[Doc] = []

    def build(self, docs: Sequence[Doc]) -> None:
        """建索引。实测 1000 篇 ~10.8 ms。"""
        self._docs = list(docs)

        sb = tantivy.SchemaBuilder()
        sb.add_text_field("body", stored=True)
        sb.add_text_field("url", stored=True)
        sb.add_text_field("title", stored=True)
        schema = sb.build()

        index = tantivy.Index(schema)
        writer = index.writer()

        for d in self._docs:
            body = _tokenize_zh((d.title or "") + " " + (d.text or ""))
            writer.add_document(
                tantivy.Document(body=body, url=d.url, title=d.title or "")
            )
        writer.commit()
        index.reload()

        self._index = index
        self._searcher = index.searcher()

    def bm25(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """词面路：返回 (doc_idx, score) 列表，按分数降序。"""
        if self._searcher is None:
            return []
        q = self._index.parse_query(_tokenize_zh(query), ["body"])
        res = self._searcher.search(q, k)
        # tantivy 0.27: res.hits 是 [(score, DocAddress), ...]
        out = []
        for score, addr in res.hits:
            doc = self._searcher.doc(addr)
            url = doc.get_first("url")
            for idx, d in enumerate(self._docs):
                if d.url == url:
                    out.append((idx, float(score)))
                    break
        return out

    def vector(self, query_vec: Sequence[float], k: int = 10) -> list[tuple[int, float]]:
        """语义路：暴力余弦，返回 (doc_idx, score)。300 篇规模不需要 ANN。"""
        scored = []
        qn = sum(x * x for x in query_vec) ** 0.5
        if qn == 0:
            return []
        for idx, d in enumerate(self._docs):
            if not d.vector:
                continue
            v = d.vector
            dot = sum(a * b for a, b in zip(query_vec, v))
            vn = sum(x * x for x in v) ** 0.5
            if vn == 0:
                continue
            scored.append((idx, dot / (qn * vn)))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]

    def fuse(self, bm25: list[tuple[int, float]], vec: list[tuple[int, float]], k: int = RRF_K) -> list[tuple[int, float]]:
        """RRF 融合两路排名（只看排名，分数不可比）。"""
        scores: dict[int, float] = {}
        for rank, (idx, _) in enumerate(bm25):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
        for rank, (idx, _) in enumerate(vec):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: -x[1])

    def search(self, query: str, query_vec: Sequence[float] | None = None, k: int = 10) -> list[tuple[int, float]]:
        """一次查询：BM25 + 向量 → RRF。"""
        bm = self.bm25(query, k=k * 2)
        if query_vec is not None:
            vc = self.vector(query_vec, k=k * 2)
            return self.fuse(bm, vc, k=RRF_K)[:k]
        return [(idx, 1.0 / (RRF_K + rank + 1)) for rank, (idx, _) in enumerate(bm)][:k]
