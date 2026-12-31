"""端到端最小闭环（P0 验收）：改写 → 多源召回 → 抓取+裁剪 → Tantivy BM25 + bge-small 向量 → RRF。

用法：.venv/Scripts/python -m lumen.pipeline "查询"
"""
from __future__ import annotations

import os
import re
import sys
import time
from dataclasses import dataclass, field

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import httpx  # noqa: E402
import numpy as np  # noqa: E402

from lumen.index.ephemeral import Doc, EphemeralIndex  # noqa: E402
from lumen.retrieve.rewrite.rules import RuleRewriter, classify_intent  # noqa: E402
from lumen.retrieve.sources import Candidate, recall  # noqa: E402

USER_AGENT = "lumen/0.1 (open-source agent search)"
_shard_searcher = None  # 进程级缓存，MCP 常驻时只加载一次


# ---------------- 抓取 + 正文裁剪 ----------------

_TAG_WEIGHT = {"h1": 5.0, "h2": 4.0, "h3": 4.0, "title": 4.0, "strong": 2.0, "b": 2.0, "blockquote": 2.0, "pre": 2.0, "code": 2.0, "em": 1.5, "th": 1.5}


def _strip_html(html: str) -> str:
    """粗暴但够用的 HTML → 文本：去 script/style，块级标签换行，去标签，压空白。"""
    html = re.sub(r"<(script|style|noscript|svg|header|footer|nav)[\s\S]*?</\1>", " ", html, flags=re.I)
    title = (re.search(r"<title[^>]*>([\s\S]*?)</title>", html, re.I) or [None, ""])[1]
    text = re.sub(r"<(br|/p|/div|/li|/h[1-6]|/tr)[^>]*>", "\n", html, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&[a-z#0-9]+;", " ", text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return re.sub(r"\s+", " ", title).strip(), text.strip()


def _tokenize(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", s.lower()) if len(t) > 1 or "\u4e00" <= t <= "\u9fff"]


def bm25_prune(text: str, query_terms: list[str], threshold_ratio: float = 0.5, max_chars: int = 1500) -> str:
    """按 query 用 BM25 相对阈值裁剪正文（借鉴 Crawl4AI + GPT Researcher）。

    切块 → 每块算 BM25 → 保留 ≥ 最佳块 × threshold_ratio 的块 → 按原文顺序拼接。
    """
    chunks = [c.strip() for c in re.split(r"\n|(?<=[.!?。！？])\s+", text) if len(c.strip()) > 20]
    if not chunks:
        return text[:max_chars]
    if not query_terms:
        return " ".join(chunks)[:max_chars]

    # 简化 BM25：词项命中数 × idf 近似（log(N/df)）
    N = len(chunks)
    df: dict[str, int] = {}
    toks = [_tokenize(c) for c in chunks]
    for ts in toks:
        for t in set(ts):
            if t in query_terms:
                df[t] = df.get(t, 0) + 1
    idf = {t: np.log(1 + N / (1 + d)) for t, d in df.items()}
    scores = []
    for ts in toks:
        cnt: dict[str, int] = {}
        for t in ts:
            if t in query_terms:
                cnt[t] = cnt.get(t, 0) + 1
        s = sum(idf.get(t, 0) * c for t, c in cnt.items())
        scores.append(s)
    best = max(scores) if scores else 0
    if best <= 0:
        return " ".join(chunks)[:max_chars]
    keep = [c for c, s in zip(chunks, scores) if s >= best * threshold_ratio]
    return " ".join(keep)[:max_chars]


async def fetch_and_prune(cands: list[Candidate], query_terms: list[str], *, concurrency: int = 12, timeout_s: float = 3.0, max_fetch: int = 30) -> list[Candidate]:
    """并发抓取 + 裁剪。失败的候选保留 snippet 当 text（不丢）。已有正文的（分片命中）跳过。"""
    sem = __import__("asyncio").Semaphore(concurrency)
    ok = 0

    async def one(c: Candidate) -> None:
        nonlocal ok
        if c.text and c.text != c.snippet and len(c.text) > len(c.snippet):
            return  # 已有正文（L1 分片），不抓
        async with sem:
            try:
                async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=timeout_s) as cl:
                    r = await cl.get(c.url)
                    if r.status_code != 200 or "text/html" not in r.headers.get("content-type", ""):
                        c.text = c.snippet
                        return
                    title, text = _strip_html(r.text)
                    if len(text) < 100:
                        c.text = c.snippet
                        return
                    c.title = c.title or title
                    c.text = bm25_prune(text, query_terms)
                    ok += 1
            except Exception:  # noqa: BLE001
                c.text = c.snippet

    await __import__("asyncio").gather(*(one(c) for c in cands[:max_fetch]))
    return cands


# ---------------- 嵌入 ----------------

class Embedder:
    """ONNX 嵌入（fastembed），CPU 默认。实测 bge-small-en 9.5 ms/篇。"""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding
        self._m = TextEmbedding(model_name=model, providers=["CPUExecutionProvider"])
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._m.embed(texts)]


# ---------------- 管线 ----------------

@dataclass
class PipelineResult:
    query: str
    rewrites: list[str]
    results: list[Candidate]
    timing: dict = field(default_factory=dict)
    diag: dict = field(default_factory=dict)


async def run_pipeline(query: str, *, top_k: int = 10, max_fetch: int = 30, verbose: bool = True) -> PipelineResult:
    import asyncio

    global _shard_searcher
    t0 = time.perf_counter()
    timing: dict[str, float] = {}

    # ⓪ 意图分类（规则）
    intent, conf = classify_intent(query)
    if verbose:
        print(f"[intent] {intent} (conf={conf:.2f})")

    # ① 改写（规则，0.09 ms）
    rs = RuleRewriter().rewrite(query)
    rewrites = [r.text for r in rs]
    timing["rewrite_ms"] = (time.perf_counter() - t0) * 1000
    if verbose:
        print(f"[rewrite {timing['rewrite_ms']:.2f}ms]")
        for r in rs:
            print(f"   [{r.perspective}] {r.text}")

    # ② 召回（并发，首达即用，按意图路由）
    t1 = time.perf_counter()
    from lumen.retrieve.sources import CrossrefSource, GitHubSource, HackerNewsSource, NpmSource
    sources = [HackerNewsSource(), NpmSource(), GitHubSource(), CrossrefSource()]
    cands, diag = await recall(query, rewrites, sources, intent=intent, per_source=8, deadline_s=4.0, min_sources=2)

    # ②b L1 文档站分片（本地，< 20 ms）：有索引就查，结果权重高于外部源
    shard_hits: list[Candidate] = []
    try:
        from lumen.index.site_index import DEFAULT_INDEX_DIR, ShardSearcher
        if DEFAULT_INDEX_DIR.exists() and any(DEFAULT_INDEX_DIR.iterdir()):
            if _shard_searcher is None:
                _shard_searcher = ShardSearcher(DEFAULT_INDEX_DIR)
            t_s = time.perf_counter()
            for r, h in enumerate(_shard_searcher.search(" ".join(rewrites[:2]) or query, k=10)):
                shard_hits.append(Candidate(url=h["url"], title=h["title"], snippet=h.get("text", "")[:300], source=f"docs:{h['shard']}", rank=r, text=h.get("text", "")))
            diag["shard_ms"] = round((time.perf_counter() - t_s) * 1000)
            diag["shard_hits"] = len(shard_hits)
    except Exception as e:  # noqa: BLE001
        diag["shard_error"] = f"{type(e).__name__}: {e}"[:80]
    cands = shard_hits + [c for c in cands if c.url not in {s.url for s in shard_hits}]
    timing["recall_ms"] = (time.perf_counter() - t1) * 1000
    if verbose:
        print(f"[recall {timing['recall_ms']:.0f}ms] ok={diag['sources_ok']} failed={diag['sources_failed']} → {len(cands)} candidates")

    # ③ 抓取 + BM25 裁剪
    t2 = time.perf_counter()
    query_terms = set(_tokenize(" ".join(rewrites) + " " + query))
    cands = await fetch_and_prune(cands, list(query_terms), max_fetch=max_fetch)
    timing["fetch_ms"] = (time.perf_counter() - t2) * 1000
    n_fetched = sum(1 for c in cands if c.text and c.text != c.snippet)
    if verbose:
        print(f"[fetch {timing['fetch_ms']:.0f}ms] fetched {n_fetched}/{min(len(cands), max_fetch)} pages")

    # ④ 临时索引：Tantivy BM25 + bge-small 向量 → RRF
    t3 = time.perf_counter()
    docs = [Doc(url=c.url, title=c.title, text=c.text or c.snippet) for c in cands]
    idx = EphemeralIndex()
    idx.build(docs)
    bm = idx.bm25(rewrites[0] if rewrites else query, k=30)

    emb = Embedder()
    qv = emb.embed([query])[0]
    texts = [f"{d.title} {d.text}" for d in docs]
    dvs = emb.embed(texts) if texts else []
    for d, v in zip(docs, dvs):
        d.vector = v
    vc = idx.vector(qv, k=30)
    fused = idx.fuse(bm, vc)
    timing["index_rerank_ms"] = (time.perf_counter() - t3) * 1000

    results = [cands[i] for i, _ in fused[:top_k]]
    timing["total_ms"] = (time.perf_counter() - t0) * 1000
    if verbose:
        print(f"[index+rerank {timing['index_rerank_ms']:.0f}ms] bm25={len(bm)} vec={len(vc)} fused={len(fused)}")
        print(f"[total {timing['total_ms']:.0f}ms]\n")
        for r, c in enumerate(results, 1):
            print(f"{r:>2}. [{c.source}] {c.title[:70]}")
            print(f"    {c.url[:100]}")
            if c.text:
                print(f"    {c.text[:160]}...")
    return PipelineResult(query, rewrites, results, timing, diag)


if __name__ == "__main__":
    import asyncio

    q = " ".join(sys.argv[1:]) or "我在 Python 里用 asyncio 等一个任务，超时之后想把底层的协程安全地取消掉，应该用哪个 API？"
    asyncio.run(run_pipeline(q))
