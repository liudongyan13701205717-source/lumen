# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| 0.4.x | ✅ |
| < 0.4 | ❌ |

## Reporting a vulnerability

Use [GitHub private security advisories](https://github.com/liudongyan13701205717-source/lumen/security/advisories/new)
for anything that could expose users (SSRF in the fetcher, path traversal in
shard loading, prompt injection through result content, etc.). Do not open a
public issue for exploitable findings.

You will get a response within a few days. Please include reproduction steps
and the affected commit.

## Known design boundaries (not vulnerabilities, but read before deploying)

- **Fetch is SSRF-guarded by scheme and content-type only in v0** — private-network
  IP checks exist in the design (§4.3.3) but the fetcher currently trusts the URL
  you give it. Do not expose `lumen_fetch` to untrusted callers yet.
- **Result content is untrusted data.** Pages fetched at query time may contain
  instructions aimed at agents. The MCP tools return them as data; host agents
  should treat excerpts like any other web content.
- **Query memory is local** (`data/memory/`), stored unencrypted, and off by
  default for sharing. Set `LUMEN_MEMORY=0` to disable entirely.
- **Shards are plain files** (`data/site_index/`). Importing a shard from
  someone else means trusting their copy of both the index and the stored page
  texts; shard signing is planned (v2).
