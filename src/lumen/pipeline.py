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
from lumen.memory import enabled as memory_enabled  # noqa: E402
from lumen.index.ephemeral import Doc, EphemeralIndex  # noqa: E402
from lumen.memory import enabled as memory_enabled  # noqa: E402
from lumen.retrieve.rewrite.rules import RuleRewriter, classify_intent  # noqa: E402
from lumen.retrieve.sources import Candidate, recall  # noqa: E402

USER_AGENT = "lumen/0.1 (open-source agent search)"
_shard_searcher = None  # 进程级缓存，MCP 常驻时只加载一次
_memory = None          # QueryMemory 单例
_embedder = None        # Embedder 单例（缓存查询用，与 ④ 共用）


def _reg_domain(u: str) -> str:
    """docs.docker.com → docker.com（评测 scoring.registered_domain 的轻量版）。"""
    h = (u or "").lower()
    if "//" in h:
        h = h.split("//", 1)[1]
    h = h.split("/")[0].split(":")[0]
    parts = h.split(".")
    if len(parts) <= 2:
        return h
    if parts[-2] in ("co", "com", "org", "net", "gov", "edu") and parts[-1] in ("uk", "cn", "jp", "au", "br", "in"):
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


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

    global _shard_searcher, _memory, _embedder
    t0 = time.perf_counter()
    timing: dict[str, float] = {}

    # ⓪ 意图分类（规则）
    intent, conf = classify_intent(query)
    if verbose:
        print(f"[intent] {intent} (conf={conf:.2f})")

    # ⓪a 查询记忆：C1 精确 → C2 语义（命中则跳过召回/抓取）
    if memory_enabled():
        try:
            from lumen.memory import QueryMemory
            if _memory is None:
                _memory = QueryMemory()
            if _embedder is None:
                _embedder = Embedder()
            qvec = np.asarray(_embedder.embed([query])[0], dtype=np.float32)
            hit = _memory.lookup_exact(query) or _memory.lookup_semantic(qvec, intent)
            if hit and hit.get("results"):
                timing["cache"] = 1.0 if hit is not _memory.lookup_exact(query) else 0.0
                timing["cache_ms"] = (time.perf_counter() - t0) * 1000
                results = [Candidate(url=r["url"], title=r["title"], snippet=r.get("excerpt", ""),
                                     source=r.get("source", ""), text=r.get("text", "") or r.get("excerpt", "")) for r in hit["results"][:top_k]]
                if verbose:
                    kind = "exact" if timing["cache"] == 0.0 else "semantic"
                    print(f"[cache {kind} hit {timing['cache_ms']:.0f}ms] {len(results)} results")
                return PipelineResult(query=query, rewrites=[hit.get("q", query)], results=results, timing=timing,
                                      diag={"cache_hit": kind})
        except Exception as e:  # noqa: BLE001
            if verbose:
                print(f"[memory error: {type(e).__name__}]")
        timing["qvec_ms"] = (time.perf_counter() - t0) * 1000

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
    from lumen.retrieve.sources import CrossrefSource, GdeltSource, GitHubSource, HackerNewsSource, NpmSource
    sources = [HackerNewsSource(), NpmSource(), GitHubSource(), CrossrefSource(), GdeltSource()]
    cands, diag = await recall(query, rewrites, sources, intent=intent, per_source=8, deadline_s=4.0, min_sources=2)

    # ②b L1 文档站分片（本地，< 20 ms）：有索引就查，结果权重高于外部源
    shard_hits: list[Candidate] = []
    try:
        from lumen.index.site_index import DEFAULT_INDEX_DIR, ShardSearcher
        if DEFAULT_INDEX_DIR.exists() and any(DEFAULT_INDEX_DIR.iterdir()):
            if _shard_searcher is None:
                _shard_searcher = ShardSearcher(DEFAULT_INDEX_DIR)
            # 只查与查询相关的分片：分片名（kubernetes/docker/react…）出现在查询或改写里才查
            qtext = (query + " " + " ".join(rewrites)).lower()
            all_ids = [s["meta"]["site_id"] for s in _shard_searcher.shards]
            matched = [sid for sid in all_ids if sid in qtext or any(e.lower() in sid for e in (rs[0].entities if rs else []) if len(e) >= 4)]
            t_s = time.perf_counter()
            if matched:
                for r, h in enumerate(_shard_searcher.search(" ".join(rewrites[:2]) or query, k=10, shards=matched)):
                    shard_hits.append(Candidate(url=h["url"], title=h["title"], snippet=h.get("text", "")[:300], source=f"docs:{h['shard']}", rank=r, text=h.get("text", "")))
            diag["shard_ms"] = round((time.perf_counter() - t_s) * 1000)
            diag["shard_hits"] = len(shard_hits)
            diag["shards_matched"] = matched
    except Exception as e:  # noqa: BLE001
        diag["shard_error"] = f"{type(e).__name__}: {e}"[:80]
    cands = shard_hits + [c for c in cands if c.url not in {s.url for s in shard_hits}]

    # ②c 导航型候选：实体 → GitHub homepage → 官网首页（分片只有深层页，没有官网首页）
    #    召回不足时（< 6 条）导航候选是主要补充；充足时也提供官网入口
    t_n = time.perf_counter()
    try:
        from lumen.retrieve.nav import nav_candidates, official_site_candidates
        entities = rs[0].entities if rs else []
        # 1) 策展映射（最高置信：pubmed → NCBI 这类 homepage 字段覆盖不到的）
        official = official_site_candidates(entities)
        # 2) GitHub homepage 导航
        nav = await nav_candidates(entities, limit=6)
        nav_hits = official + nav
        if nav_hits and verbose:
            print(f"[nav {round((time.perf_counter()-t_n)*1000)}ms] {len(nav_hits)} candidates: {[c.url for c in nav_hits[:3]]}")
        seen = {c.url.split("#")[0] for c in cands}
        cands = cands + [c for c in nav_hits if c.url.split("#")[0] not in seen]
        diag["nav_hits"] = len(nav_hits)
        diag["official_hits"] = len(official)
    except Exception as e:  # noqa: BLE001
        diag["nav_error"] = f"{type(e).__name__}: {e}"[:80]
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

    # ④ 临时索引：Tantivy BM25 + bge-small 向量 → RRF（封装成 _rank，研究循环复用）
    t3 = time.perf_counter()
    emb = _embedder or Embedder()
    qv = np.asarray(emb.embed([query])[0], dtype=np.float32)

    def _rank(pool: list[Candidate]) -> tuple[list[tuple[int, float]], list[Candidate], float]:
        """对候选池建临时索引、双路融合、权威度加成。返回 (排序后的 (下标,分), 池, top5 平均余弦)。"""
        docs = [Doc(url=c.url, title=c.title, text=c.text or c.snippet) for c in pool]
        idx = EphemeralIndex()
        idx.build(docs)
        bm = idx.bm25(rewrites[0] if rewrites else query, k=30)
        texts = [f"{d.title} {d.text}" for d in docs]
        dvs = emb.embed(texts) if texts else []
        for d, v in zip(docs, dvs):
            d.vector = v
        vc = idx.vector(qv, k=30)
        fused = idx.fuse(bm, vc)
        vec_by_idx = dict(vc)

        def _authority_boost(c: Candidate, url_lower: str) -> float:
            if c.source == "nav:official":
                from lumen.retrieve.nav import ENTITY_SITES
                ents = [e for e in (rs[0].entities if rs else []) if e.lower() in ENTITY_SITES]
                if ents:
                    # 主体 = 查询文本中最早出现的命中实体
                    subject = min(ents, key=lambda e: query.lower().find(e.lower()) if query.lower().find(e.lower()) >= 0 else 10**9)
                    mapped = ENTITY_SITES[subject.lower()][0]
                    m = _reg_domain(mapped)
                    if m and (_reg_domain(url_lower) == m or _reg_domain(url_lower).endswith(m) or m.endswith(_reg_domain(url_lower))):
                        return 0.35
                return 0.0
            if c.source == "nav:homepage":
                host = url_lower.split("/")[2] if "//" in url_lower else ""
                for e in (rs[0].entities if rs else []):
                    el = e.lower()
                    if len(el) >= 4 and el in host:
                        return 0.25
            return 0.0

        boosted = [(i, s + _authority_boost(pool[i], pool[i].url.lower())) for i, s in fused]
        boosted.sort(key=lambda x: -x[1])
        top5_cos = [vec_by_idx.get(i, 0.0) for i, _ in boosted[:5]]
        avg_cos = sum(top5_cos) / len(top5_cos) if top5_cos else 0.0
        return boosted, pool, avg_cos

    boosted, pool, avg_cos = _rank(cands)
    timing["index_rerank_ms"] = (time.perf_counter() - t3) * 1000

    # ④b 迭代研究循环（设计 §4.3.5）：首轮质量差时，用备选改写再召回一轮
    # 触发（任一）：结果 < 5 条；top-5 平均余弦 < 0.55（相关 0.75+/无关 0.4，实验 2f）；
    #              来源单一；**查询实体在 top-5 的标题+正文里全部缺席**（如查 Rust 却全是 TS 结果）
    # 预算：1 轮、deadline 2.5s；采纳条件：合并重排后质量 ≥ 首轮
    # 主体实体（entities[0] = 最独特的那个）缺席于 top-5 → 触发
    # （"查 Rust 却全是 TS 结果"；通用词 async 在场不算数）
    _lead = (rs[0].entities[0].lower() if rs and rs[0].entities else "")
    ents_missing = bool(_lead) and len(_lead) >= 3 and not any(
        _lead in (pool[i].title + " " + (pool[i].text or pool[i].snippet)).lower()
        for i, _ in boosted[:5])
    if len(boosted) < 5 or avg_cos < 0.55 or len({pool[i].source for i, _ in boosted[:5]}) <= 1 or ents_missing:
        t_r = time.perf_counter()
        try:
            q2 = rewrites[1] if len(rewrites) > 1 else query
            from lumen.retrieve.sources import CrossrefSource, GdeltSource, GitHubSource, HackerNewsSource, NpmSource
            c2, d2 = await recall(query, [q2, rewrites[2] if len(rewrites) > 2 else query], sources, intent=intent,
                                  per_source=6, deadline_s=2.5, min_sources=1)
            seen_urls = {c.url.split("#")[0] for c in cands}
            new = [c for c in c2 if c.url.split("#")[0] not in seen_urls][:12]
            if verbose:
                print(f"[research] trigger(avg_cos={avg_cos:.2f}, n={len(boosted)}) → round2: +{len(new)} new candidates")
            if new:
                query_terms2 = list(query_terms)
                new = await fetch_and_prune(new, query_terms2, max_fetch=10, timeout_s=2.0)
                merged = cands + new
                boosted2, pool2, avg2 = _rank(merged)
                if avg2 >= avg_cos or len(boosted2) > len(boosted) * 2:
                    boosted, pool, avg_cos = boosted2, pool2, avg2
                    diag["research_adopted"] = True
                diag["research"] = {"trigger_avg_cos": float(avg_cos), "new": len(new), "round2_ms": round((time.perf_counter() - t_r) * 1000)}
        except Exception as e:  # noqa: BLE001
            diag["research_error"] = f"{type(e).__name__}: {e}"[:80]
        timing["research_ms"] = (time.perf_counter() - t_r) * 1000

    results = [pool[i] for i, _ in boosted[:top_k]]
    timing["total_ms"] = (time.perf_counter() - t0) * 1000

    # ⑦ 存入查询记忆（只存成功查询；qvec 在 ⓪a 已算好）
    try:
        if memory_enabled() and "qvec_ms" in timing and len(results) >= 3:
            _memory.store(query, qvec, intent, [
                {"url": c.url, "title": c.title, "source": c.source,
                 "excerpt": (c.text or c.snippet or "")[:600], "text": (c.text or "")[:2000]}
                for c in results])
    except Exception:  # noqa: BLE001
        pass

    if verbose:
        print(f"[index+rerank {timing['index_rerank_ms']:.0f}ms] fused={len(boosted)} avg_cos={avg_cos:.3f}")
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
