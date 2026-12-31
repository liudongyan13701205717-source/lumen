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
