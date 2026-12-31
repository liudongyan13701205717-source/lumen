# Lumen

**Open-source web search for AI agents. No API key. No server. Runs on CPU.**

Lumen is an MCP server that lets Claude, Cursor, opencode, or any MCP client search the web with a full natural-language sentence — Chinese or English — and get back ranked results with query-relevant excerpts.

It is built to replace keyword-only search tools that choke on sentences (e.g. Bing RSS, which effectively matches only the first word).

```
You:   kubernetes pod 一直 CrashLoopBackOff 怎么排查是哪个容器启动失败
Lumen: 1. Determine the Reason for Pod Failure — kubernetes.io
       2. Troubleshooting Applications — kubernetes.io
       3. kubectl-debug — github.com
```

## Why

| | Bing RSS | Exa / Tavily | **Lumen** |
|---|---|---|---|
| Full-sentence query | ❌ first word only | ✅ | ✅ |
| API key | none | **required, paid** | **none** |
| Server / GPU | — | their infra | **none — runs on your laptop** |
| Chinese → English docs | ❌ | ✅ | ✅ |
| Open source | — | ❌ | ✅ Apache-2.0 |
| Freshness | index lag | index lag | fetched at query time |

## How it works (30 seconds)

Traditional engines pre-build a web-scale index, then look it up. Lumen flips that: **the index is built at query time**, over a few hundred candidates, in milliseconds.

```
query ─► rewrite (rules, 0.1 ms) ─► recall (open APIs + local doc shards, 1–3 s)
      ─► fetch & prune (BM25, 1–4 s) ─► ephemeral index (Tantivy BM25 + bge-small vectors, 10 ms)
      ─► RRF fuse ─► ranked results with excerpts
```

Four sources, fused by Reciprocal Rank Fusion:

1. **Local documentation shards** (optional, pre-built): kubernetes.io, react.dev, docker docs… Tantivy + vectors on disk. 300 pages = 1.7 MB.
2. **Open APIs**: GitHub, npm, Hacker News (Algolia), Crossref — routed by query intent.
3. **Query-time fetch**: pages are fetched when you search, so results are never stale.
4. **On-device reranking**: `bge-small-en-v1.5` via ONNX Runtime, 9.5 ms/doc on CPU.

## Install

**Requirements:** Python 3.11+ (3.14 recommended), ~200 MB disk, no GPU, no API keys.

```bash
git clone https://github.com/liudongyan13701205717-source/lumen
cd lumen
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -e ".[mcp]"
```

If PyPI is slow (mainland China), use a mirror:

```bash
pip install -e ".[mcp]" -i https://mirrors.aliyun.com/pypi/simple
export HF_ENDPOINT=https://hf-mirror.com    # model downloads
```

## Use as MCP server

Add to `opencode.jsonc` (or Claude Desktop / Cursor config):

```jsonc
"lumen": {
  "type": "local",
  "command": ["D:\\path\\to\\lumen\\.venv\\Scripts\\python.exe", "-m", "lumen.mcp_server"],
  "enabled": true
}
```

Three tools appear:

| Tool | What it does |
|---|---|
| `lumen_search` | `query` → ranked results with excerpts. `limit`, `intent` optional. |
| `lumen_fetch` | `url` → clean text. Pass `query` to keep only relevant passages. |
| `lumen_shards` | `list` / `build` local doc shards. Makes tech queries 10× faster. |

Then just ask your agent: *"search for how to cancel an asyncio task after timeout"*.

**Optional — build doc shards** (one-time, ~15 s each):

```bash
lumen shard build kubernetes
lumen shard build docker
```

Or from the agent: *"use lumen_shards to build the kubernetes shard"*.

## Use from the command line

```bash
lumen search "why doesn't my docker node process receive SIGTERM"
lumen fetch https://kubernetes.io/docs/tasks/debug/ --query "CrashLoopBackOff"
lumen shard list
```

## Benchmarks (measured, Ryzen 9 8940HX, 2026-12-31)

| Step | CPU | Notes |
|---|---|---|
| Tantivy index, 1000 docs | 10.8 ms | BM25 path |
| bge-small-en embed, 1 doc | 9.5 ms | ONNX, vs 2,736 ms with llama.cpp gguf |
| Rule rewrite | 0.09 ms | vs 27,867 ms with a 1.7B LLM on CPU |
| Rule rewrite (Chinese → English) | 0.09 ms | `协程 超时 取消` → `coroutine timeout cancel` |
| End-to-end cold query | 4–7 s | first call loads model; 2–6 s after |
| Shard query | 10 ms | 300 pages, local |

Quality: bge-small-en ranks the right English doc for a Chinese query at MRR 0.92 (6-query probe).

**Honest limits** (see `docs/p0-baseline.md`):
- Without doc shards, tech-documentation queries underperform Bing (0.19 vs 0.34 nDCG@10 on a 10-query probe) because open APIs don't index docs sites. With the kubernetes shard built, the k8s query hits #1.
- Cold-query latency is 4–7 s vs Exa's ~1 s. Shards and caching (P1) bring this down.
- Some doc sites (docs.python.org, sqlite.org, nodejs.org) are unreachable from mainland China without a proxy; shards for those must be built elsewhere and copied.

## Project status

**Alpha.** P2 done: graded-relevance eval (50 queries, manually annotated), official-site knowledge panel (40+ curated entities), GDELT news source (auto-circuit-breaks when unreachable), 7 doc shards. **Under strict graded nDCG@10, Lumen now beats Bing overall (0.240 vs 0.229): academic +0.12, agent +0.07, entity +0.06, tech +0.04. Only news lags (-0.24) while GDELT is network-blocked — it auto-recovers.

Design doc: `docs/superpowers/specs/2026-12-31-lumen-agent-search-engine-design.md` (in the parent repo).
Measured numbers: `docs/p0-baseline.md`.

## License

Apache-2.0. Models used (bge-small-en-v1.5, Qwen3-Embedding) are Apache-2.0.
