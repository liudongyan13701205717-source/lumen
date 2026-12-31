"""导航型候选：查询实体 → GitHub 仓库 homepage → 官网 URL。

解决"react useEffect... → 理想答案是 react.dev"这类查询：
分片里只有深层文档页，没有官网首页；GitHub API 的 homepage 字段是项目官网的权威映射。

机制：
  1. 从改写里拿实体（react / crawl4ai / tavily）
  2. GitHub search/repositories?q=<entity>（按 stars 降序）
  3. 取 top-3 仓库的 homepage 字段 + html_url
  4. 产出两类候选：官网首页（高分）+ 仓库页（正常分）

用法：async nav_candidates(rewrites, entities) -> list[Candidate]
"""
from __future__ import annotations

import asyncio

import httpx

from lumen.retrieve.sources import USER_AGENT, Candidate

_GITHUB_CACHE: dict[str, list[dict]] = {}

# 策展映射：高频技术实体 → 官方文档入口（GitHub homepage 字段覆盖不到的：政府 API、无仓库的项目等）
# 键是小写实体名；值是 (官方文档 URL, 简介)。命中时产出 nav:official 候选。
ENTITY_SITES: dict[str, tuple[str, str]] = {
    "pubmed": ("https://www.ncbi.nlm.nih.gov/books/NBK25497/", "PubMed E-utilities API docs"),
    "arxiv": ("https://info.arxiv.org/help/api/user-manual.html", "arXiv API user manual"),
    "openalex": ("https://docs.openalex.org/", "OpenAlex API docs"),
    "crossref": ("https://api.crossref.org/", "Crossref REST API"),
    "sqlite": ("https://www.sqlite.org/wal.html", "SQLite docs (WAL)"),
    "python": ("https://docs.python.org/3/", "Python 3 documentation"),
    "asyncio": ("https://docs.python.org/3/library/asyncio.html", "Python asyncio docs"),
    "nodejs": ("https://nodejs.org/docs/latest/api/", "Node.js API docs"),
    "fastapi": ("https://fastapi.tiangolo.com/", "FastAPI docs"),
    "pydantic": ("https://docs.pydantic.dev/", "Pydantic docs"),
    "sqlalchemy": ("https://docs.sqlalchemy.org/", "SQLAlchemy docs"),
    "aiohttp": ("https://docs.aiohttp.org/", "aiohttp docs"),
    "redis": ("https://redis.io/docs/latest/", "Redis docs"),
    "graphql": ("https://graphql.org/learn/", "GraphQL learn"),
    "docker": ("https://docs.docker.com/", "Docker docs"),
    "kubernetes": ("https://kubernetes.io/docs/home/", "Kubernetes docs"),
    "react": ("https://react.dev/learn", "React docs"),
    "vue": ("https://vuejs.org/guide/introduction.html", "Vue.js guide"),
    "nextjs": ("https://nextjs.org/docs", "Next.js docs"),
    "vite": ("https://vite.dev/guide/", "Vite guide"),
    "django": ("https://docs.djangoproject.com/en/stable/", "Django docs"),
    "ansible": ("https://docs.ansible.com/", "Ansible docs"),
    "npm": ("https://docs.npmjs.com/about-the-public-npm-registry", "npm registry docs"),
    "github": ("https://docs.github.com/en/rest", "GitHub REST API docs"),
    "brave": ("https://api-dashboard.search.brave.com/app/documentation/web-search", "Brave Search API docs"),
    "tavily": ("https://docs.tavily.com/", "Tavily docs"),
    "exa": ("https://docs.exa.ai/", "Exa docs"),
    "commoncrawl": ("https://commoncrawl.org/get-started", "Common Crawl get started"),
    "gdelt": ("https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/", "GDELT DOC 2.0 API"),
    "jina": ("https://jina.ai/reader/", "Jina Reader"),
    "firecrawl": ("https://docs.firecrawl.dev/", "Firecrawl docs"),
    "crawl4ai": ("https://docs.crawl4ai.com/", "Crawl4AI docs"),
    "splade": ("https://github.com/naver/splade", "SPLADE"),
    "colbert": ("https://github.com/stanford-futuredata/ColBERT", "ColBERT"),
    "tantivy": ("https://docs.rs/tantivy/latest/tantivy/", "Tantivy docs"),
    "tokio": ("https://tokio.rs/tokio/tutorial", "Tokio tutorial"),
    "tantivy-bm25": ("https://docs.rs/tantivy/latest/tantivy/", "Tantivy docs"),
    "opensearch": ("https://opensearch.org/docs/latest/", "OpenSearch docs"),
    "httpx": ("https://www.python-httpx.org/", "HTTPX docs"),
    "dynamodb": ("https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/", "DynamoDB dev guide"),
}


def official_site_candidates(entities: list[str]) -> list[Candidate]:
    """策展映射命中 → 官方文档候选（高置信，等价于知识面板）。"""
    out: list[Candidate] = []
    for e in entities:
        el = e.lower()
        if el in ENTITY_SITES:
            url, desc = ENTITY_SITES[el]
            out.append(Candidate(url=url, title=f"{e} — official docs", snippet=desc, source="nav:official", rank=len(out)))
    return out


async def nav_candidates(entities: list[str], *, limit: int = 6, timeout_s: float = 6.0) -> list[Candidate]:
    """按实体逐个查 GitHub 仓库（每实体一次），返回官网/仓库候选。

    实体按"越短越核心"排序：项目名（react）比 API 名（useEffectCleanupFunction）更像导航目标。
    """
    if not entities:
        return []
    # 短实体优先（项目名），长的可能只是查询里的普通技术词
    ordered = sorted({e for e in entities if len(e) >= 3 and not e.replace(".", "").isdigit()}, key=len)
    out: list[Candidate] = []
    async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}, timeout=timeout_s) as c:
        for ent in ordered[:4]:  # 每个实体查一次，各取 top-2；总量用 limit 控制
            key = f"ent:{ent}"
            if key in _GITHUB_CACHE:
                repos = _GITHUB_CACHE[key]
            else:
                try:
                    r = await c.get("https://api.github.com/search/repositories",
                                    params={"q": ent, "per_page": 2, "sort": "stars", "order": "desc"})
                    r.raise_for_status()
                    repos = r.json().get("items", [])
                except Exception:  # noqa: BLE001
                    repos = []
                _GITHUB_CACHE[key] = repos
            for j, repo in enumerate(repos[:2]):
                stars = repo.get("stargazers_count", 0)
                home = (repo.get("homepage") or "").strip()
                if home.startswith("http") and "github" not in home:
                    out.append(Candidate(url=home, title=f"{repo.get('full_name','')} — official site",
                                         snippet=(repo.get("description") or "")[:300], source="nav:homepage", rank=len(out),
                                         extra={"stars": stars, "repo": repo.get("full_name")}))
                out.append(Candidate(url=repo["html_url"], title=repo.get("full_name", ""),
                                     snippet=(repo.get("description") or "")[:300], source="nav:repo", rank=len(out),
                                     extra={"stars": stars}))
            if len(out) >= limit:
                break
    return out[:limit]
