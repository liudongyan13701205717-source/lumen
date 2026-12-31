"""L1 文档站分片索引：llms.txt / sitemap.xml → 抓取 → 本地持久索引（Tantivy BM25 + bge-small 向量）。

设计 §4.0 的 L1 重新定义：不是 CC Parquet 社区分片，而是"文档站直抓"——
一台笔记本装得下 top N 技术文档站（5–20 万页，500MB–2GB），预建、本地查询、可分发。

入口优先级：llms.txt（直接 Markdown）> sitemap.xml（HTML → 正文）。
索引格式：Tantivy 目录 + 向量 .npy（np.float32），一个站一个分片，合并查询用 RRF。

用法：
  .venv/Scripts/python -m lumen.index.site_index build <site_id>     # 建一个站
  .venv/Scripts/python -m lumen.index.site_index list                 # 列出已建分片
  .venv/Scripts/python -m lumen.index.site_index search <query>       # 查所有分片
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import tantivy  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_INDEX_DIR = Path(os.environ.get("LUMEN_DATA_DIR", HERE.parent.parent.parent.parent / "data")) / "site_index"
USER_AGENT = "lumen/0.1 (open-source agent search; documentation shard builder)"

# 已知文档站注册表（当次可达性 2027-01-01：✅ 可达 / ⚠️ 间歇 / ❌ 国内超时）
# sitemap 路径以实测为准；很多站的 sitemap 不在根目录。
SITES: dict[str, dict] = {
    # ---- 当次可达 ----
    "kubernetes": {"name": "Kubernetes", "root": "https://kubernetes.io", "sitemap": "https://kubernetes.io/sitemap.xml", "lang": "en", "reachable": True},
    "docker": {"name": "Docker Docs", "root": "https://docs.docker.com", "sitemap": "https://docs.docker.com/sitemap.xml", "lang": "en", "reachable": True},
    "react": {"name": "React", "root": "https://react.dev", "llms_txt": "https://react.dev/llms.txt", "sitemap": "https://react.dev/sitemap.xml", "lang": "en", "reachable": True},
    "nextjs": {"name": "Next.js", "root": "https://nextjs.org", "sitemap": "https://nextjs.org/sitemap.xml", "lang": "en", "reachable": True},
    "vuejs": {"name": "Vue.js", "root": "https://vuejs.org", "sitemap": "https://vuejs.org/sitemap.xml", "lang": "en", "reachable": True},
    "vite": {"name": "Vite", "root": "https://vite.dev", "sitemap": "https://vite.dev/sitemap.xml", "lang": "en", "reachable": True},
    "django": {"name": "Django", "root": "https://docs.djangoproject.com", "sitemap": "https://docs.djangoproject.com/sitemap.xml", "lang": "en", "reachable": True},
    "ansible": {"name": "Ansible", "root": "https://docs.ansible.com", "sitemap": "https://docs.ansible.com/sitemap.xml", "lang": "en", "reachable": True},
    "mdn": {"name": "MDN Web Docs", "root": "https://developer.mozilla.org", "sitemap": "https://developer.mozilla.org/sitemap.xml", "lang": "en", "reachable": True},
    "docsrs": {"name": "docs.rs (Rust)", "root": "https://docs.rs", "sitemap": "https://docs.rs/sitemap.xml", "lang": "en", "reachable": True},
    "httpx": {"name": "HTTPX", "root": "https://www.python-httpx.org", "sitemap": "https://httpx.readthedocs.io/sitemap.xml", "lang": "en", "reachable": True},
    # ---- 间歇 / 路径待确认 ----
    "postgres": {"name": "PostgreSQL", "root": "https://www.postgresql.org/docs", "sitemap": "https://www.postgresql.org/docs/sitemap.xml", "lang": "en", "reachable": False},
    "python": {"name": "Python 3 Docs", "root": "https://docs.python.org/3", "lang": "en", "reachable": False},
    # ---- 国内当次不可达（需在别处建好后拷贝） ----
    "node": {"name": "Node.js", "root": "https://nodejs.org/docs/latest", "sitemap": "https://nodejs.org/docs/latest/sitemap.xml", "lang": "en", "reachable": False},
    "sqlite": {"name": "SQLite", "root": "https://www.sqlite.org", "lang": "en", "reachable": False},
    "fastapi": {"name": "FastAPI", "root": "https://fastapi.tiangolo.com", "sitemap": "https://fastapi.tiangolo.com/sitemap.xml", "lang": "en", "reachable": False},
    "pydantic": {"name": "Pydantic", "root": "https://docs.pydantic.dev", "sitemap": "https://docs.pydantic.dev/sitemap.xml", "lang": "en", "reachable": False},
    "sqlalchemy": {"name": "SQLAlchemy", "root": "https://docs.sqlalchemy.org", "sitemap": "https://docs.sqlalchemy.org/sitemap.xml", "lang": "en", "reachable": False},
    "aiohttp": {"name": "aioHTTP", "root": "https://docs.aiohttp.org", "sitemap": "https://docs.aiohttp.org/sitemap.xml", "lang": "en", "reachable": False},
    "redis": {"name": "Redis", "root": "https://redis.io", "sitemap": "https://redis.io/sitemap.xml", "lang": "en", "reachable": False},
}


@dataclass
class Page:
    url: str
    title: str
    text: str          # 裁剪后的正文（≤ 2000 字符）
    section: str = ""  # llms.txt 里的分组标题
    vector: list[float] | None = None


@dataclass
class ShardMeta:
    site_id: str
    name: str
    root: str
    n_pages: int = 0
    n_failed: int = 0
    built_at: float = 0.0
    build_seconds: float = 0.0
    entry: str = ""          # llms.txt | sitemap.xml
    pages: list[dict] = field(default_factory=list)   # [{url, title, section}]
    texts: list[str] = field(default_factory=list)    # 与 pages 对齐的正文（≤ 2000 字符），查询时直接用，免抓取


# ---------------- URL 发现 ----------------

def _normalize(base: str, href: str) -> str:
    from urllib.parse import urljoin, urldefrag
    u, _ = urldefrag(urljoin(base, href))
    return u


async def discover_llms_txt(client: httpx.AsyncClient, url: str) -> list[tuple[str, str, str]]:
    """解析 llms.txt → [(url, title, section)]。"""
    r = await client.get(url)
    r.raise_for_status()
    out, section = [], ""
    for line in r.text.splitlines():
        if line.startswith("#"):
            section = line.lstrip("#").strip()
        m = re.match(r"^\s*[-*]\s*\[([^\]]+)\]\(([^)]+)\)", line)
        if m:
            out.append((_normalize(url, m.group(2)), m.group(1).strip(), section))
    return out


async def discover_sitemap(client: httpx.AsyncClient, url: str, *, limit: int = 5000) -> list[tuple[str, str, str]]:
    """解析 sitemap.xml（含 sitemapindex）→ [(url, '', '')]。"""
    r = await client.get(url)
    r.raise_for_status()
    locs = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", r.text)
    if "<sitemapindex" in r.text:
        out: list[tuple[str, str, str]] = []
        for sub in locs[:20]:
            try:
                out += await discover_sitemap(client, sub, limit=limit - len(out))
            except Exception:  # noqa: BLE001
                pass
            if len(out) >= limit:
                break
        return out
    return [(u.strip(), "", "") for u in locs[:limit]]


# ---------------- 抓取 ----------------

def _strip_html(html: str) -> tuple[str, str]:
    html = re.sub(r"<(script|style|noscript|svg|header|footer|nav|aside)[\s\S]*?</\1>", " ", html, flags=re.I)
    m = re.search(r"<title[^>]*>([\s\S]*?)</title>", html, re.I)
    title = re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
    # 取 <main> 或 <article> 优先
    body = html
    for tag in ("main", "article"):
        mm = re.search(rf"<{tag}[^>]*>([\s\S]*?)</{tag}>", html, re.I)
        if mm and len(mm.group(1)) > 1000:
            body = mm.group(1)
            break
    body = re.sub(r"<(br|/p|/div|/li|/h[1-6]|/tr|/pre)[^>]*>", "\n", body, flags=re.I)
    body = re.sub(r"<[^>]+>", " ", body)
    body = re.sub(r"&[a-z#0-9]+;", " ", body)
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"\n\s*\n+", "\n", body)
    return title, body.strip()[:6000]


async def fetch_pages(client: httpx.AsyncClient, items: list[tuple[str, str, str]], *, concurrency: int = 8, timeout_s: float = 8.0, max_pages: int = 3000, same_root: str = "") -> tuple[list[Page], int]:
    sem = asyncio.Semaphore(concurrency)
    pages: list[Page] = []
    failed = 0
    lock = asyncio.Lock()

    async def one(url: str, title_hint: str, section: str) -> None:
        nonlocal failed
        if same_root and not url.startswith(same_root):
            return
        async with sem:
            try:
                r = await client.get(url, follow_redirects=True, timeout=timeout_s)
                if r.status_code != 200:
                    async with lock:
                        failed += 1
                    return
                ct = r.headers.get("content-type", "")
                if "text/html" in ct:
                    title, text = _strip_html(r.text)
                elif "text/plain" in ct or "markdown" in ct or url.endswith(".md"):
                    title, text = title_hint, r.text
                else:
                    async with lock:
                        failed += 1
                    return
                if len(text) < 80:
                    async with lock:
                        failed += 1
                    return
                async with lock:
                    pages.append(Page(url=url, title=title or title_hint, text=text[:2000], section=section))
            except Exception:  # noqa: BLE001
                async with lock:
                    failed += 1

    await asyncio.gather(*(one(u, t, s) for u, t, s in items[:max_pages]))
    return pages, failed


# ---------------- 索引 ----------------

def build_tantivy(pages: list[Page], path: Path) -> None:
    sb = tantivy.SchemaBuilder()
    sb.add_text_field("body", stored=False)
    sb.add_text_field("url", stored=True)
    sb.add_text_field("title", stored=True)
    sb.add_text_field("section", stored=True)
    schema = sb.build()
    path.mkdir(parents=True, exist_ok=True)
    index = tantivy.Index(schema, path=str(path))
    writer = index.writer(heap_size=50_000_000)
    for p in pages:
        writer.add_document(tantivy.Document(body=f"{p.title} {p.section} {p.text}", url=p.url, title=p.title, section=p.section))
    writer.commit()
    writer.wait_merging_threads()


def build_vectors(pages: list[Page], embedder) -> np.ndarray:
    texts = [f"{p.title}. {p.section}. {p.text[:800]}" for p in pages]
    vecs = list(embedder(texts)) if texts else []
    arr = np.asarray(vecs, dtype=np.float32)
    # L2 归一化，后面点积即余弦
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return arr / norms


def _embed_fn():
    from fastembed import TextEmbedding
    m = TextEmbedding(model_name="BAAI/bge-small-en-v1.5", providers=["CPUExecutionProvider"])
    def embed(texts: list[str]):
        for i in range(0, len(texts), 64):
            for v in m.embed(texts[i:i + 64]):
                yield list(map(float, v))
    return embed


# ---------------- 命令 ----------------

async def cmd_build(site_id: str, index_dir: Path, *, max_pages: int = 3000) -> None:
    site = SITES.get(site_id)
    if not site:
        print(f"unknown site {site_id}; known: {', '.join(SITES)}")
        sys.exit(1)
    t0 = time.perf_counter()
    async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}, follow_redirects=True) as client:
        items: list[tuple[str, str, str]] = []
        entry = ""
        if site.get("llms_txt"):
            try:
                items = await discover_llms_txt(client, site["llms_txt"])
                entry = "llms.txt"
            except Exception as e:  # noqa: BLE001
                print(f"llms.txt failed ({type(e).__name__}), falling back to sitemap")
        if not items and site.get("sitemap"):
            items = await discover_sitemap(client, site["sitemap"])
            entry = "sitemap.xml"
        if not items:
            print("no pages discovered; abort")
            sys.exit(2)
        print(f"[{site_id}] discovered {len(items)} URLs via {entry}; fetching up to {max_pages}...")
        pages, failed = await fetch_pages(client, items, max_pages=max_pages, same_root=site["root"])
    t_fetch = time.perf_counter() - t0
    print(f"[{site_id}] fetched {len(pages)} pages, {failed} failed, {t_fetch:.1f}s")

    # 过滤非文档页（首页、404、版权页等）
    pages = [p for p in pages if len(p.text) >= 200 and not re.search(r"/(404|license|privacy|terms|copyright|about)[^/]*$", p.url)]
    print(f"[{site_id}] {len(pages)} pages after filter")

    shard_dir = index_dir / site_id
    shard_dir.mkdir(parents=True, exist_ok=True)
    build_tantivy(pages, shard_dir / "tantivy")
    t1 = time.perf_counter()
    print(f"[{site_id}] tantivy built in {t1 - t0 - t_fetch:.1f}s; embedding {len(pages)} pages...")
    vecs = build_vectors(pages, _embed_fn())
    t2 = time.perf_counter()
    np.save(shard_dir / "vectors.npy", vecs)
    meta = ShardMeta(site_id=site_id, name=site["name"], root=site["root"], n_pages=len(pages), n_failed=failed,
                     built_at=time.time(), build_seconds=t2 - t0, entry=entry,
                     pages=[{"url": p.url, "title": p.title, "section": p.section} for p in pages],
                     texts=[p.text for p in pages])
    (shard_dir / "meta.json").write_text(json.dumps(asdict(meta), ensure_ascii=False, indent=1), encoding="utf-8")
    size_mb = sum(f.stat().st_size for f in shard_dir.rglob("*") if f.is_file()) / 1e6
    print(f"[{site_id}] done: {len(pages)} pages, {size_mb:.1f} MB, embed {t2 - t1:.1f}s, total {t2 - t0:.1f}s → {shard_dir}")


def cmd_list(index_dir: Path) -> None:
    if not index_dir.exists():
        print("(no shards)")
        return
    for d in sorted(index_dir.iterdir()):
        mp = d / "meta.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6
            print(f"{m['site_id']:<12} {m['n_pages']:>5} pages  {size:>7.1f} MB  {m['entry']:<12} {m['name']}")


class ShardSearcher:
    """加载所有分片，跨分片 RRF 查询。"""

    def __init__(self, index_dir: Path, embedder=None) -> None:
        self.shards: list[dict] = []
        self._embed = embedder or _embed_fn()
        for d in sorted(index_dir.iterdir()) if index_dir.exists() else []:
            mp = d / "meta.json"
            if not mp.exists():
                continue
            meta = json.loads(mp.read_text(encoding="utf-8"))
            idx = tantivy.Index.open(str(d / "tantivy"))
            vecs = np.load(d / "vectors.npy")
            self.shards.append({"meta": meta, "tantivy": idx, "vectors": vecs, "searcher": idx.searcher()})

    def search(self, query: str, *, k: int = 10, bm25_k: int = 30, vec_k: int = 30, shards: list[str] | None = None) -> list[dict]:
        """跨分片查询。`shards` 指定分片 id 列表（None = 全部）。
        建议传入与查询实体匹配的分片，避免跨站噪声。"""
        qv = np.asarray(next(iter(self._embed([query]))), dtype=np.float32)
        qv = qv / (np.linalg.norm(qv) or 1)
        use = self.shards if not shards else [s for s in self.shards if s["meta"]["site_id"] in shards] or self.shards
        all_bm, all_vec = [], []
        for sh in use:
            meta, searcher, vecs = sh["meta"], sh["searcher"], sh["vectors"]
            pages = meta["pages"]
            # BM25
            q = sh["tantivy"].parse_query(query, ["title", "body"])
            url_to_i = {p["url"]: i for i, p in enumerate(pages)}
            for score, addr in searcher.search(q, bm25_k).hits:
                doc = searcher.doc(addr)
                url = doc.get_first("url")
                i = url_to_i.get(url, -1)
                txt = (meta.get("texts") or [""] * len(pages))[i] if 0 <= i < len(meta.get("texts", [])) else ""
                all_bm.append({"url": url, "title": doc.get_first("title") or "", "shard": meta["site_id"], "section": doc.get_first("section") or "", "_bm": float(score), "text": txt})
            # 向量
            sims = vecs @ qv
            top = np.argsort(-sims)[:vec_k]
            for i in top:
                all_vec.append({"url": pages[i]["url"], "title": pages[i]["title"], "shard": meta["site_id"], "section": pages[i]["section"], "_vec": float(sims[i]), "text": (meta.get("texts") or [""] * len(pages))[i] if i < len(meta.get("texts", [])) else ""})
        # RRF 融合
        scores: dict[str, float] = {}
        by_url: dict[str, dict] = {}
        for lst in (all_bm, all_vec):
            for r, c in enumerate(lst):
                key = c["url"]
                scores[key] = scores.get(key, 0) + 1 / (60 + r + 1)
                if key not in by_url:
                    by_url[key] = c
                else:
                    by_url[key].setdefault("_bm", c.get("_bm"))
                    by_url[key].setdefault("_vec", c.get("_vec"))
                    if not by_url[key].get("text") and c.get("text"):
                        by_url[key]["text"] = c["text"]
        out = sorted(by_url.values(), key=lambda c: -scores[c["url"]])
        for c in out:
            c["score"] = scores[c["url"]]
        return out[:k]


def cmd_search(index_dir: Path, query: str, k: int) -> None:
    t0 = time.perf_counter()
    s = ShardSearcher(index_dir)
    t_load = time.perf_counter() - t0
    t1 = time.perf_counter()
    res = s.search(query, k=k)
    t_q = time.perf_counter() - t1
    print(f"[{len(s.shards)} shards, load {t_load:.2f}s, query {t_q * 1000:.0f}ms]")
    for r, c in enumerate(res, 1):
        print(f"{r:>2}. [{c['shard']}] {c['title'][:70]}")
        print(f"    {c['url'][:100]}   bm25={c.get('_bm', 0):.2f} cos={c.get('_vec', 0):.3f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(0)
    cmd, index_dir = args[0], DEFAULT_INDEX_DIR
    if cmd == "build":
        asyncio.run(cmd_build(args[1], index_dir, max_pages=int(args[2]) if len(args) > 2 else 3000))
    elif cmd == "list":
        cmd_list(index_dir)
    elif cmd == "search":
        cmd_search(index_dir, " ".join(args[1:]), k=10)
    else:
        print(__doc__)
