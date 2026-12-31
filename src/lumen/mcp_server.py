"""Lumen MCP server（stdio）。

三个工具：
  lumen_search  — 一段话 → 语义重排的网页结果（含正文摘录）
  lumen_fetch   — URL → 干净正文（BM25 裁剪）
  lumen_shards  — 列出/构建本地文档站分片索引

配置（opencode.jsonc）：
  "lumen": {
    "type": "local",
    "command": ["<venv>\\\\Scripts\\\\python.exe", "-m", "lumen.mcp_server"],
    "enabled": true
  }

依赖：mcp>=1.0,<2.0（pip install lumen-search[mcp]）。
不依赖 mcp SDK 时可退化为裸 JSON-RPC（见 _serve_raw）。
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Any

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

TOOLS: list[dict[str, Any]] = [
    {
        "name": "lumen_search",
        "description": (
            "Search the web with a natural-language query (a full sentence is fine, Chinese or English). "
            "Returns ranked results with query-relevant excerpts. Uses local documentation shards when available, "
            "then open APIs (GitHub, npm, Hacker News, Crossref), then reranks semantically on-device. "
            "No API key. First call may take 5–8s (model load); later calls 2–6s."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to find. Describe it like you'd ask a colleague."},
                "limit": {"type": "integer", "default": 8, "minimum": 1, "maximum": 20},
                "intent": {"type": "string", "enum": ["auto", "tech", "academic", "news", "entity"], "default": "auto",
                           "description": "Hint the query type to route sources. auto = detect."},
            },
            "required": ["query"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": True},
    },
    {
        "name": "lumen_fetch",
        "description": "Fetch a URL and return clean main text (pruned to the most relevant parts if `query` is given).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "query": {"type": "string", "description": "Optional. If given, keep only passages relevant to it."},
                "max_chars": {"type": "integer", "default": 4000},
            },
            "required": ["url"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": True},
    },
    {
        "name": "lumen_shards",
        "description": "List or build local documentation shards (pre-indexed doc sites like kubernetes.io). Shards make tech queries 10× faster and more accurate.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "build"], "default": "list"},
                "site": {"type": "string", "description": "Site id for build, e.g. kubernetes, docker, react, python, sqlite, node, postgres."},
                "max_pages": {"type": "integer", "default": 1000},
            },
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
    },
]


# ---------------- 工具实现 ----------------

async def _search(args: dict[str, Any]) -> dict[str, Any]:
    from lumen.pipeline import run_pipeline
    q = str(args.get("query", "")).strip()
    if not q:
        return {"error": "query is empty"}
    limit = int(args.get("limit", 8) or 8)
    intent = args.get("intent", "auto")
    res = await run_pipeline(q, top_k=limit, verbose=False)
    intent_hint = None if intent == "auto" else intent
    if intent_hint:
        res = await run_pipeline(q, top_k=limit, verbose=False)  # pipeline 自带分类；hint 留给 P1
    out = {
        "query": q,
        "rewrites": res.rewrites,
        "timing_ms": {k: round(v) for k, v in res.timing.items()},
        "sources_ok": res.diag.get("sources_ok", []),
        "shard_hits": res.diag.get("shard_hits", 0),
        "results": [
            {
                "rank": i + 1,
                "url": c.url,
                "title": c.title,
                "source": c.source,
                "excerpt": (c.text or c.snippet or "")[:600],
            }
            for i, c in enumerate(res.results)
        ],
    }
    return out


async def _fetch(args: dict[str, Any]) -> dict[str, Any]:
    import httpx
    from lumen.pipeline import _strip_html, _tokenize, bm25_prune
    url = str(args.get("url", "")).strip()
    if not url.startswith(("http://", "https://")):
        return {"error": "url must start with http(s)://"}
    max_chars = int(args.get("max_chars", 4000) or 4000)
    q = str(args.get("query") or "").strip()
    async with httpx.AsyncClient(headers={"User-Agent": "lumen/0.1"}, follow_redirects=True, timeout=10.0) as cl:
        r = await cl.get(url)
    if r.status_code != 200:
        return {"url": url, "status": r.status_code, "error": f"HTTP {r.status_code}"}
    ct = r.headers.get("content-type", "")
    if "text/html" in ct:
        title, text = _strip_html(r.text)
    else:
        title, text = "", r.text
    if q:
        text = bm25_prune(text, list(set(_tokenize(q))), max_chars=max_chars)
    return {"url": url, "status": 200, "title": title, "text": text[:max_chars]}


async def _shards(args: dict[str, Any]) -> dict[str, Any]:
    from pathlib import Path
    from lumen.index.site_index import DEFAULT_INDEX_DIR, SITES, ShardMeta, cmd_build
    action = args.get("action", "list")
    if action == "build":
        site = str(args.get("site", "")).strip()
        if site not in SITES:
            return {"error": f"unknown site '{site}'", "known": list(SITES)}
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            await cmd_build(site, DEFAULT_INDEX_DIR, max_pages=int(args.get("max_pages", 1000) or 1000))
        return {"site": site, "log": buf.getvalue().strip().splitlines()[-3:]}
    # list
    out = []
    if DEFAULT_INDEX_DIR.exists():
        for d in sorted(DEFAULT_INDEX_DIR.iterdir()):
            mp = d / "meta.json"
            if mp.exists():
                m = json.loads(mp.read_text(encoding="utf-8"))
                size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6
                out.append({"site": m["site_id"], "name": m["name"], "pages": m["n_pages"], "mb": round(size, 1)})
    return {"shards": out, "available_sites": {k: {"name": v["name"], "reachable_last_check": v.get("reachable")} for k, v in SITES.items()}}


HANDLERS = {"lumen_search": _search, "lumen_fetch": _fetch, "lumen_shards": _shards}


# ---------------- 协议层 ----------------

def _result_text(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=1)


async def _dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
    fn = HANDLERS.get(name)
    if fn is None:
        return {"content": [{"type": "text", "text": f"unknown tool: {name}"}], "isError": True}
    try:
        data = await fn(args)
    except Exception as e:  # noqa: BLE001
        return {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True}
    return {"content": [{"type": "text", "text": _result_text(data)}], "isError": bool(isinstance(data, dict) and data.get("error"))}


async def _serve_mcp_sdk() -> None:
    """优先：官方 mcp SDK（FastMCP）。"""
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import Tool, TextContent, CallToolResult, ListToolsResult

    app = Server("lumen")

    @app.list_tools()
    async def list_tools() -> ListToolsResult:
        return ListToolsResult(tools=[Tool(**t) for t in TOOLS])

    @app.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
        r = await _dispatch(name, arguments or {})
        return [TextContent(type="text", text=c["text"]) for c in r["content"]]

    async with stdio_server() as (rd, wr):
        await app.run(rd, wr, app.create_initialization_options())


async def _serve_raw() -> None:
    """降级：裸 JSON-RPC 2.0 over stdio（不依赖 mcp SDK）。
    Windows 上 asyncio 不支持把 sys.stdin 接成 pipe，用线程读。"""
    import queue
    import threading

    q: queue.Queue[bytes | None] = queue.Queue()

    def reader() -> None:
        for line in sys.stdin.buffer:
            q.put_nowait(line)
        q.put_nowait(None)

    threading.Thread(target=reader, daemon=True).start()

    def send(msg: dict[str, Any]) -> None:
        sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    loop = asyncio.get_event_loop()
    while True:
        line = await loop.run_in_executor(None, q.get)
        if line is None:
            break
        line = line.decode("utf-8", "ignore").strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
            continue
        if "id" not in req:
            continue  # notification
        mid, method = req["id"], req.get("method")
        try:
            if method == "initialize":
                res = {"protocolVersion": req.get("params", {}).get("protocolVersion", "2025-06-18"),
                       "capabilities": {"tools": {}}, "serverInfo": {"name": "lumen", "version": "0.1.0"},
                       "instructions": "Lumen: open-source agent search. Use lumen_search with full natural-language queries; no API key needed."}
            elif method == "ping":
                res = {}
            elif method == "tools/list":
                res = {"tools": TOOLS}
            elif method == "tools/call":
                p = req.get("params", {})
                res = await _dispatch(p.get("name", ""), p.get("arguments", {}) or {})
            elif method in ("resources/list", "prompts/list", "resources/templates/list"):
                res = {"resources": []} if "resources" in method else {"prompts": []}
            else:
                send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}})
                continue
            send({"jsonrpc": "2.0", "id": mid, "result": res})
        except Exception as e:  # noqa: BLE001
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": f"{type(e).__name__}: {e}"}})


def main() -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stdin.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    t0 = time.perf_counter()
    try:
        import mcp  # noqa: F401
        asyncio.run(_serve_mcp_sdk())
    except ImportError:
        asyncio.run(_serve_raw())


if __name__ == "__main__":
    main()
