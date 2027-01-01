# Contributing to Lumen

Thanks for considering a contribution! Lumen is an open-source agent search engine: query-time retrieval, no API key, no server, CPU-friendly.

## Development setup

**Requirements:** Python 3.11+ (3.14 recommended), [uv](https://docs.astral.sh/uv/) recommended but optional.

```bash
git clone https://github.com/liudongyan13701205717-source/lumen
cd lumen
uv venv --python 3.14 .venv        # or: python -m venv .venv
uv pip install --python .venv -e ".[dev,mcp]" --index-url https://mirrors.aliyun.com/pypi/simple
```

If PyPI works for you, drop the `--index-url` flag. Model downloads go through
`HF_ENDPOINT=https://hf-mirror.com` by default in code; set your own if needed.

## Running the tests

```bash
.venv/Scripts/python -m pytest tests/ -q        # Windows
.venv/bin/python -m pytest tests/ -q            # Linux/macOS
```

All tests are offline and fast (< 1 s). They cover the scoring functions, the
rule-based rewriter, the ephemeral index (Tantivy BM25 + vector RRF), and the
query memory (including vector-alignment regression tests).

Lint:

```bash
.venv/Scripts/python -m ruff check src/ tests/
```

## Trying your changes end-to-end

```bash
lumen search "how do I cancel an asyncio task after a timeout"
lumen shard build kubernetes          # build a doc shard (~15 s)
lumen mcp                             # run the MCP server on stdio
```

Network-dependent behaviour (open-API recall, fetching) varies by region and
time; don't treat a single failed fetch as a regression. The eval suite
(`lumen eval`) is the tool for measuring quality — see `docs/p0-baseline.md`
for how numbers were produced.

## Adding a documentation shard

Shards are pre-built indexes of doc sites (Tantivy + vectors, ~1 MB / 300 pages):

1. Register the site in `SITES` inside `src/lumen/index/site_index.py`
   (root URL + `llms.txt` and/or `sitemap.xml` path).
2. Build it: `lumen shard build <site_id> [max_pages]`.
3. Verify: `lumen shard list` and a spot-check query.
4. Note the site's regional reachability in the `reachable` flag — it is
   measured at a point in time and will change.

Shards must be buildable offline and copyable between machines; never require
a server.

## Pull requests

- One logical change per PR; include the "why" in the description.
- Run `pytest` and `ruff check` before pushing — CI does the same.
- If you change ranking behaviour, include before/after numbers from
  `lumen eval` (the query sets are in `src/lumen/eval/`).
- Prefer measurements over assertions: the codebase follows "quality numbers
  or it didn't happen".

## Reporting bugs

Open an issue with: the query, expected vs actual top results, `lumen_search`'s
`timing_ms` / diag output, and your OS + Python version. See
`.github/ISSUE_TEMPLATE/bug_report.md`.

## Project conventions

- Honest limits over marketing: the README and docs state measured numbers and
  known weaknesses explicitly.
- No API keys in the default path; optional keys are enhancements, never requirements.
- No reverse-engineered search endpoints in the default recall path.
- Citations matter: results carry URLs and excerpts so agents can verify.
