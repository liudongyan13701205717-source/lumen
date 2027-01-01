# Changelog

All notable changes to Lumen are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/) · Versioning: [SemVer](https://semver.org/).

## [0.4.0] - 2027-01-01

### Added
- **Research loop**: when quality signals are bad (too few results, low semantic
  score, single source, or the lead entity is missing from all top results), a
  second recall round runs with alternative rewrites; adopted only if the merged
  ranking measures better. Fires on ~20% of queries.
- **GDELT news source** (`/news` intent) with health-based circuit breaking.
- Lead-entity extraction (Rust, Exa, and other TitleCase project names) feeding
  both navigation candidates and the research-loop trigger.
- `lumen_search` MCP output now includes `cache_hit` and `research` fields.

### Fixed
- `json.dumps` crash on numpy scalars in the eval diag (root cause of
  "missing eval result files"; traceback was hidden by stdout buffering).
- Eval saves results **before** printing the summary and hard-exits, immune to
  ONNX/jieba atexit hangs.
- Query-memory vector alignment on same-key overwrite (overwrite used to
  silently drop other entries' vectors).
- Duplicate store logic in `QueryMemory.store` (two layered fixes had
  conflicted; rewritten as one coherent block).

### Measured (50-query graded eval, vs Bing RSS baseline)
- nDCG@10 **0.305 vs 0.227** · MRR **0.691 vs 0.465** · Recall@10 0.547 vs 0.473
- academic +0.16 · entity +0.155 · tech +0.074 · news +0.015 · agent -0.015

### Held-out validation (25 never-tuned queries)
- nDCG@10 **0.248 vs 0.185** — gains generalize, not overfit.

## [0.3.0] - 2027-01-01

### Added
- **Query memory**: L1 exact cache (TTL 1 h) + L2 semantic cache
  (cosine ≥ 0.90, TTL 7 d), JSON+npz persistence, atomic writes, LRU 200.
  Repeat queries return in ~10 ms instead of 5–8 s.
- Navigation candidates: entities → GitHub repo `homepage` → official sites,
  with a curated `ENTITY_SITES` knowledge panel (40+ entries).
- Intent routing for shards (a react query only searches the react shard —
  kills cross-site noise).

### Measured
- nDCG@10 0.242 vs Bing 0.242 (tie) · MRR 0.573 vs 0.491 (win).

## [0.2.0] - 2026-12-31

### Added
- 7 documentation shards via llms.txt / sitemap (kubernetes, docker, react,
  nextjs, vuejs, vite, django; 1,927 pages, 10 MB, ~15 s each to build).
- Graded-relevance evaluation (0–3) with manually annotated queries and
  standard nDCG — replacing a domain-match heuristic that inflated both sides.
- ONNX Runtime embedding path: bge-small-en 9.5 ms/doc on CPU (vs 2,736 ms
  with llama.cpp gguf).

### Measured
- nDCG@10 0.248 vs Bing 0.185 on the held-out set (generalization check).

## [0.1.0] - 2026-12-31

### Added
- Query-time retrieval pipeline: rule rewrite → multi-source recall (GitHub,
  npm, Hacker News, Crossref, GDELT) → fetch + BM25 prune → ephemeral index
  (Tantivy BM25 + bge-small vectors, RRF k=60) → semantic rerank.
- MCP server on stdio (raw JSON-RPC, zero SDK dependency):
  `lumen_search` / `lumen_fetch` / `lumen_shards`.
- CLI: `lumen search / fetch / shard / mcp / eval`.
- P0 baseline measurements: CPU embed 9.5 ms/doc, rewrite 0.09 ms,
  Tantivy 1,000-doc index in 10.8 ms.
- Design doc + three research surveys + all experiment scripts.

[0.4.0]: https://github.com/liudongyan13701205717-source/lumen/compare/0.3.0...0.4.0
[0.3.0]: https://github.com/liudongyan13701205717-source/lumen/compare/0.2.0...0.3.0
[0.2.0]: https://github.com/liudongyan13701205717-source/lumen/compare/0.1.0...0.2.0
[0.1.0]: https://github.com/liudongyan13701205717-source/lumen/releases/tag/v0.1.0
