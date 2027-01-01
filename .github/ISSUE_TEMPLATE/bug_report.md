---
name: Bug report
about: Something returned wrong results, crashed, or misbehaved
title: "[bug] "
labels: bug
assignees: ""
---

**Query that failed**

```
<the exact lumen_search query or CLI command>
```

**Expected vs actual**

Expected: <what a good top-5 would look like>
Actual (top 3):

```
<results from lumen_search output>
```

**Diagnostics** (from the `lumen_search` tool output)

- `timing_ms`: <paste>
- `sources_ok` / `shard_hits` / `cache_hit` / `research`: <paste>

**Environment**

- OS: <e.g. Windows 11>
- Python: <output of `.venv/Scripts/python --version`>
- Lumen version / commit: <git rev-parse --short HEAD>
- Shards built: <output of `lumen shard list`>
- Region / proxy: <whether you need a proxy for github.com etc.>

**Notes**

Search quality varies by network region — if a source timed out, that's in
`timing_ms` / `sources_ok` above. The known-weak areas (fresh news without
GDELT access, sites with no shard) are listed in the README; only report those
if the README's explanation doesn't match what you saw.
