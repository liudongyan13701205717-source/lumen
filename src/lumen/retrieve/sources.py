"""召回层：多源并发 + 健康度 + 首达即用。

设计 §4.3.2。Source 协议借鉴 GPT Researcher 的 requires_scraping / cacheable 声明式契约。
v0 实现 3 个当次实测可达的源（HN Algolia、npm、Crossref）+ 2 个条件源（GitHub、arXiv）。
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Protocol

import httpx

USER_AGENT = "lumen/0.1 (open-source agent search; +https://github.com/lumen)"


@dataclass
class Candidate:
    url: str
    title: str
    snippet: str = ""
    source: str = ""
    rank: int = 0
    # 语义坐标（召回阶段通常没有，抓取+嵌入后补）
    vector: list[float] | None = None
    # 抓取后的正文（BM25 裁剪后）
    text: str = ""
    extra: dict = field(default_factory=dict)


@dataclass
class Health:
    ok: bool = True
    last_ok: float = 0.0       # time.monotonic()
    consecutive_fail: int = 0
    suspended_until: float = 0.0
    p50_ms: float = 0.0


class Source(Protocol):
    name: str
    requires_scraping: bool    # False = snippet 已含足够内容
    cacheable: bool
    covers: set[str]           # {"tech","academic","news","zh","entity","code","qa"}

    async def search(self, query: str, rewrites: list[str], limit: int) -> list[Candidate]: ...


class HttpSource:
    """HTTP 源的基类：并发、超时、健康度、熔断。"""

    name = "http"
    requires_scraping = True
    cacheable = True
    covers: set[str] = set()
    timeout_s = 4.0

    def __init__(self) -> None:
        self.health = Health()

    async def fetch_json(self, client: httpx.AsyncClient, url: str, params: dict | None = None) -> dict | list | None:
        r = await client.get(url, params=params, timeout=self.timeout_s)
        r.raise_for_status()
        return r.json()

    async def search(self, query: str, rewrites: list[str], limit: int) -> list[Candidate]:
        raise NotImplementedError

    # ---- 健康度 / 熔断（借鉴 SearXNG suspended_times 的分级）----
    def record_success(self, ms: float) -> None:
        h = self.health
        h.ok, h.last_ok, h.consecutive_fail = True, time.monotonic(), 0
        h.p50_ms = 0.7 * h.p50_ms + 0.3 * ms if h.p50_ms else ms

    def record_failure(self, status: int | None) -> None:
        h = self.health
        h.consecutive_fail += 1
        h.ok = False
        now = time.monotonic()
        if status == 429:
            h.suspended_until = now + 600          # 10 min
        elif status in (403, 503):
            h.suspended_until = now + 3600         # 1 h
        elif h.consecutive_fail >= 3:
            h.suspended_until = now + 300          # 5 min
        else:
            h.suspended_until = now + 30

    @property
    def suspended(self) -> bool:
        return time.monotonic() < self.health.suspended_until


# ---------------- 具体源 ----------------

class HackerNewsSource(HttpSource):
    """HN Algolia：无文档化配额，实测 1.0 s。covers tech/qa/news。
    HN 是 AND 匹配，查询太长会 0 结果——用 rewrites 里最短的（source_query）或截到 2 个词。"""
    name = "hn"
    requires_scraping = True
    covers = {"tech", "qa", "news", "entity"}

    async def search(self, query: str, rewrites: list[str], limit: int) -> list[Candidate]:
        # 优先用 source_query（最短），且最多 2 个词
        q = rewrites[0] if rewrites else query
        words = q.split()
        if len(words) > 2:
            q = " ".join(words[:2])
        async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}) as c:
            d = await self.fetch_json(c, "https://hn.algolia.com/api/v1/search", {"query": q, "hitsPerPage": limit})
        out = []
        for i, h in enumerate(d.get("hits", [])):
            url = h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}"
            out.append(Candidate(url=url, title=h.get("title") or (h.get("story_text") or "")[:80],
                                 snippet=(h.get("comment_text") or h.get("story_text") or "")[:300],
                                 source="hn", rank=i, extra={"points": h.get("points"), "created": h.get("created_at_i")}))
        return out


class NpmSource(HttpSource):
    """npm registry search：无文档化配额，实测 0.9 s。covers tech（JS 包）。"""
    name = "npm"
    requires_scraping = True   # 需要抓 README
    covers = {"tech", "code"}

    async def search(self, query: str, rewrites: list[str], limit: int) -> list[Candidate]:
        async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}) as c:
            d = await self.fetch_json(c, "https://registry.npmjs.org/-/v1/search", {"text": query, "size": limit})
        out = []
        for i, o in enumerate(d.get("objects", [])):
            p = o.get("package", {})
            out.append(Candidate(url=f"https://www.npmjs.com/package/{p.get('name')}", title=p.get("name", ""),
                                 snippet=p.get("description", ""), source="npm", rank=i,
                                 extra={"version": p.get("version"), "downloads": o.get("downloads", {}).get("monthly")}))
        return out


class CrossrefSource(HttpSource):
    """Crossref：无硬配额，实测 3.9 s；带 mailto 进 polite pool。covers academic。"""
    name = "crossref"
    requires_scraping = False   # 有摘要/标题
    cacheable = True
    covers = {"academic"}
    timeout_s = 6.0

    async def search(self, query: str, rewrites: list[str], limit: int) -> list[Candidate]:
        async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}) as c:
            d = await self.fetch_json(c, "https://api.crossref.org/works", {"query": query, "rows": limit, "mailto": "lumen@example.org"})
        out = []
        for i, it in enumerate(d.get("message", {}).get("items", [])):
            doi = it.get("DOI", "")
            out.append(Candidate(url=f"https://doi.org/{doi}", title=(it.get("title") or [""])[0],
                                 snippet=(it.get("abstract") or "")[:300], source="crossref", rank=i,
                                 extra={"doi": doi, "cited": it.get("is-referenced-by-count"), "year": (it.get("issued") or {}).get("date-parts", [[None]])[0][0]}))
        return out


class GdeltSource(HttpSource):
    """GDELT DOC 2.0：全球新闻标题+URL，15 分钟粒度，官方 5 秒 1 次。covers news。
    只回最近的文章（按日期降序是默认），适合"最新/融资/发布"类查询。"""
    name = "gdelt"
    requires_scraping = False   # 标题+URL 就是结果
    cacheable = True
    covers = {"news"}
    timeout_s = 8.0

    async def search(self, query: str, rewrites: list[str], limit: int) -> list[Candidate]:
        # GDELT 是关键词引擎，用最短改写；多词用引号会过严，空格 AND
        q = (rewrites[0] if rewrites else query).split()
        q = " ".join(q[:4])
        params = {"query": f"{q} sourcelang:english", "mode": "ArtList", "maxrecords": limit,
                  "format": "json", "sort": "DateDesc"}
        async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}, timeout=self.timeout_s) as c:
            d = await self.fetch_json(c, "https://api.gdeltproject.org/api/v2/doc/doc", params)
        out = []
        for i, a in enumerate(d.get("articles", [])):
            out.append(Candidate(url=a.get("url", ""), title=a.get("title", ""),
                                 snippet=f"{a.get('domain', '')} · {a.get('seendate', '')}", source="gdelt", rank=i,
                                 extra={"domain": a.get("domain"), "seen": a.get("seendate"), "lang": a.get("language")}))
        return out


class GitHubSource(HttpSource):
    """GitHub repo search：无 key 10/min。covers tech/code。"""
    name = "github"
    requires_scraping = True
    covers = {"tech", "code"}
    timeout_s = 5.0

    async def search(self, query: str, rewrites: list[str], limit: int) -> list[Candidate]:
        async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}) as c:
            d = await self.fetch_json(c, "https://api.github.com/search/repositories", {"q": query, "per_page": min(limit, 10)})
        out = []
        for i, r in enumerate(d.get("items", [])):
            out.append(Candidate(url=r["html_url"], title=r.get("full_name", ""), snippet=(r.get("description") or "")[:300],
                                 source="github", rank=i, extra={"stars": r.get("stargazers_count"), "lang": r.get("language")}))
        return out


# ---------------- 调度器 ----------------

def rrf_fuse(rankings: list[list[Candidate]], k: int = 60, weights: list[float] | None = None) -> list[Candidate]:
    """RRF 融合多源结果。按 URL 去重，保留首次出现的 Candidate。"""
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = {}
    by_url: dict[str, Candidate] = {}
    for w, ranking in zip(weights, rankings):
        for r, c in enumerate(ranking):
            key = c.url.split("#")[0]
            scores[key] = scores.get(key, 0.0) + w / (k + r + 1)
            by_url.setdefault(key, c)
    return sorted(by_url.values(), key=lambda c: -scores[c.url.split("#")[0]])


async def recall(
    query: str,
    rewrites: list[str],
    sources: list[Source],
    *,
    intent: str | None = None,
    per_source: int = 8,
    deadline_s: float = 4.0,
    min_sources: int = 2,
) -> tuple[list[Candidate], dict]:
    """并发召回 + 首达即用 + 健康度排序。

    返回 (融合后的候选, 诊断信息)。
    """
    # 1. 按 covers 过滤 + 健康度排序（可达的、成功率高的排前面）
    usable = [s for s in sources if not s.suspended and (intent is None or intent in s.covers)]
    usable.sort(key=lambda s: (not s.health.ok, s.health.p50_ms))

    # 2. 每个源用第一个改写（关键词版）查
    q = rewrites[0] if rewrites else query
    results: list[list[Candidate]] = []
    diag = {"sources_tried": [], "sources_ok": [], "sources_failed": [], "elapsed_ms": {}}

    async def run_one(s: Source) -> None:
        diag["sources_tried"].append(s.name)
        t0 = time.perf_counter()
        try:
            rs = await s.search(q, rewrites, per_source)
            s.record_success((time.perf_counter() - t0) * 1000)
            diag["sources_ok"].append(s.name)
            diag["elapsed_ms"][s.name] = round((time.perf_counter() - t0) * 1000)
            if rs:
                results.append(rs)
        except httpx.HTTPStatusError as e:
            s.record_failure(e.response.status_code)
            diag["sources_failed"].append(f"{s.name}:{e.response.status_code}")
        except Exception as e:  # noqa: BLE001
            s.record_failure(None)
            diag["sources_failed"].append(f"{s.name}:{type(e).__name__}")

    # 3. 首达即用：等到 >= min_sources 个源成功 或 deadline 到，然后取消其余
    tasks = [asyncio.create_task(run_one(s)) for s in usable]
    loop = asyncio.get_event_loop()
    t_start = loop.time()
    pending = set(tasks)
    while pending and len(results) < min_sources:
        remaining = deadline_s - (loop.time() - t_start)
        if remaining <= 0:
            break
        done_set, pending = await asyncio.wait(pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
        for t in done_set:
            diag["n_completed"] = diag.get("n_completed", 0) + 1
    for t in pending:
        t.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)

    fused = rrf_fuse(results)
    diag["n_pending_cancelled"] = len(pending)
    diag.pop("n_completed", None)  # 仅内部计数，不外泄
    return fused, diag
