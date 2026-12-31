"""lumen CLI。

  lumen search "一段话"            搜索
  lumen fetch <url> [--query Q]    抓正文
  lumen shard list                 列出分片
  lumen shard build <site> [N]     建分片
  lumen mcp                        启动 MCP server（stdio）
  lumen eval [--n 10] [--no-bing]  跑评测
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys


def main(argv: list[str] | None = None) -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    ap = argparse.ArgumentParser(prog="lumen", description="Open-source agent search engine (query-time retrieval, CPU-friendly).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search", help="search with a natural-language query")
    s.add_argument("query", nargs="+")
    s.add_argument("-k", "--top-k", type=int, default=8)
    s.add_argument("--json", action="store_true")

    f = sub.add_parser("fetch", help="fetch a URL and return clean text")
    f.add_argument("url")
    f.add_argument("--query", default="")
    f.add_argument("--max-chars", type=int, default=4000)

    sh = sub.add_parser("shard", help="manage local documentation shards")
    shs = sh.add_subparsers(dest="shard_cmd", required=True)
    shs.add_parser("list")
    b = shs.add_parser("build")
    b.add_argument("site")
    b.add_argument("max_pages", nargs="?", type=int, default=1000)

    sub.add_parser("mcp", help="start MCP server on stdio")

    e = sub.add_parser("eval", help="run evaluation")
    e.add_argument("--n", type=int, default=10)
    e.add_argument("--no-bing", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "search":
        from lumen.pipeline import run_pipeline
        q = " ".join(args.query)
        res = asyncio.run(run_pipeline(q, top_k=args.top_k, verbose=not args.json))
        if args.json:
            print(json.dumps({"query": q, "rewrites": res.rewrites, "timing_ms": {k: round(v) for k, v in res.timing.items()},
                              "results": [{"rank": i + 1, "url": c.url, "title": c.title, "source": c.source,
                                           "excerpt": (c.text or c.snippet or "")[:600]} for i, c in enumerate(res.results)]},
                             ensure_ascii=False, indent=1))
    elif args.cmd == "fetch":
        from lumen.mcp_server import _fetch
        r = asyncio.run(_fetch({"url": args.url, "query": args.query, "max_chars": args.max_chars}))
        print(json.dumps(r, ensure_ascii=False, indent=1))
    elif args.cmd == "shard":
        from lumen.index.site_index import DEFAULT_INDEX_DIR, cmd_build, cmd_list
        if args.shard_cmd == "list":
            cmd_list(DEFAULT_INDEX_DIR)
        else:
            asyncio.run(cmd_build(args.site, DEFAULT_INDEX_DIR, max_pages=args.max_pages))
    elif args.cmd == "mcp":
        from lumen.mcp_server import main as mcp_main
        mcp_main()
    elif args.cmd == "eval":
        sys.argv = ["run_eval", "--n", str(args.n)] + (["--no-bing"] if args.no_bing else [])
        from lumen.eval.run_eval import main as eval_main
        asyncio.run(eval_main())


if __name__ == "__main__":
    main()
