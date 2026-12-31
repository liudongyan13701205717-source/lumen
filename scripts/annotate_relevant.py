"""给 queries_v0.json 补 `relevant` 分级标注（P2 评测修复）。

标注原则：这个页面能不能回答这个问题？
  3 = 权威精确页；2 = 官方同站其他页；1 = 生态相关（包页、仓库页、知名第三方）；0 = 无关
用 P1 四轮评测里出现过的真实 top-10 URL 作为候选池，人工判定 grade。

用法：python scripts/annotate_relevant.py  → 原地更新 queries_v0.json
"""
import json
from pathlib import Path

Q = Path(__file__).resolve().parents[1] / "src" / "lumen" / "eval" / "queries_v0.json"

# 人工标注：query_id → {url_pattern: grade}
# 只标注"评测中真实出现过、且旧规则判错"的 URL，加上已知的生态等价页。
ANNOTATIONS: dict[str, dict[str, int]] = {
    # ---- tech ----
    "T01": {
        "docs.python.org/3/library/asyncio-task.html": 3,
        "docs.python.org/3/library/asyncio": 2,
        "github.com/python/cpython": 2,          # CPython 仓库的 asyncio 源码
        "pypi.org/project/asyncio": 1,
        "runoob.com/python3/python-asyncio": 1,   # 菜鸟教程能回答
        "liaoxuefeng.com/books/python/async": 1,
        "github.com/0n3r0/aiobase": 1,            # asyncio 用法示例仓库（README 有 wait_for 说明）
    },
    "T02": {
        "docs.rs/tokio/latest/tokio/time/fn.timeout": 3,
        "docs.rs/tokio": 2,
        "tokio.rs/tokio/tutorial": 3,
        "tokio.rs": 2,
        "github.com/tokio-rs/tokio": 2,
        "crates.io/crates/tokio": 1,
        "99designs.com/tech-blog/blog/2012/02/17/async-task": 0,  # 无关（不是 Rust）
    },
    "T03": {
        "docs.docker.com/engine/reference/run": 3,
        "docs.docker.com/engine/reference/builder": 2,
        "github.com/nodejs/docker-node": 3,
        "github.com/nodejs/docker-node/blob/main/docs": 3,
        "docs.docker.com/engine/containers": 2,
        "docs.docker.com/reference/cli/docker/container/run": 2,
        "github.com/adamwiggins/sigterm": 1,      # 通用 sigterm 处理，能部分回答
        "nodejs.org/api/process": 2,
    },
    "T04": {
        "sqlite.org/wal": 3,
        "sqlite.org/pragma": 3,
        "sqlite.org": 2,
        "sqlite.org/index": 2,
        "github.com/necat101/sqlite-deployment-safety-lab": 0,
        "github.com/sqlite/sqlite": 2,
    },
    "T05": {
        "react.dev/reference/react/useeffect": 3,
        "react.dev/learn/synchronizing-with-effects": 3,
        "react.dev/reference/react/useeffect#": 3,
        "react.dev": 2,
        "react.dev/reference/react": 2,
        "react.dev/learn": 2,
        "github.com/facebook/react": 2,
        "npmjs.com/package/react": 1,
        "clientside.dev/blog/react-use-effect": 1,
    },
    "T06": {
        "kubernetes.io/docs/tasks/debug/debug-application/debug-pods": 3,
        "kubernetes.io/docs/tasks/debug/debug-application": 3,
        "kubernetes.io/docs/tasks/debug/debug-application/determine-reason-pod-failure": 3,
        "kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle": 3,
        "kubernetes.io": 1,
        "kubernetes.io/docs/tasks/debug": 2,
        "github.com/kubernetes/kubernetes": 2,
        "github.com/ExpediaGroup/container-startup-autoscaler": 0,  # 不是排查文档
    },
    "T07": {
        "git-scm.com/book/en/v2/git-internals-maintaining-and-data-recovery": 3,
        "github.com/newren/git-filter-repo": 3,
        "git-scm.com/docs/git-filter-branch": 3,
        "git-scm.com/book": 2,
        "git-scm.com": 2,
        "github.com/Sir-Ripley/RepoSecretsPurge": 1,
        "github.com/jhradilek/purge-history": 1,
        "github.com/Shopify/active_shipping/commit": 0,
    },
    "T08": {
        "developer.mozilla.org/en-us/docs/web/http/status/412": 3,
        "developer.mozilla.org/en-us/docs/web/http/status/409": 3,
        "developer.mozilla.org/en-us/docs/web/http/status": 2,
        "developer.mozilla.org": 2,
        "rfc-editor.org/rfc/rfc9110": 3,
        "npmjs.com/package/maf-rest": 0,
    },
    "T09": {
        "postgresql.org/docs/current/using-explain": 3,
        "postgresql.org/docs/current": 2,
        "postgresql.org": 2,
        "postgresql.org/docs": 2,
        "jberkus.github.io/explain_explained": 1,
        "explain.depesz.com": 1,
        "pgmustard.com": 1,
        "github.com/dalibo/pev2": 1,
        "github.com/youdozi/postgres-partial-index-explain-ex": 1,
        "github.com/achille250/postgresql-performance-tuning": 1,
    },
    "T10": {
        "docs.docker.com/compose/networking": 3,
        "docs.docker.com/compose/compose-file/05-services": 2,
        "docs.docker.com/network": 2,
        "docs.docker.com/compose": 2,
        "docs.docker.com/compose/gettingstarted": 2,
        "docs.docker.com": 1,
        "github.com/docker/compose": 2,
        "github.com/docker/awesome-compose": 1,
    },
    # ---- academic ----
    "A01": {
        "arxiv.org/abs/2104.08663": 3,
        "github.com/beir-cellar/beir": 3,
        "arxiv.org/abs/2308.11332": 3,
        "arxiv.org": 2,
        "github.com/embeddings-benchmark/mteb": 2,
        "doi.org/10.70314/is.2024.scai.538": 0,
    },
    "A02": {
        "arxiv.org/abs/2111.00396": 3,
        "arxiv.org/abs/2004.12832": 3,
        "arxiv.org/abs/2107.05720": 3,
        "arxiv.org/abs": 2,
        "github.com/stanford-futuredata/colbert": 2,
        "densepose.org": 0,
        "dictionary.cambridge.org": 0,
    },
    "A03": {
        "arxiv.org/abs/2212.10496": 3,
        "arxiv.org/abs/2303.07678": 3,
        "arxiv.org/abs/2305.14283": 3,
        "arxiv.org/abs": 2,
    },
    "A04": {
        "arxiv.org/abs/2004.12832": 3,
        "arxiv.org/abs/2112.01488": 3,
        "github.com/stanford-futuredata/colbert": 3,
        "arxiv.org/abs": 2,
    },
    "A05": {
        "dl.acm.org/doi/10.1145/1571941.1572114": 3,
        "arxiv.org/abs/2107.05720": 1,
        "arxiv.org/abs/2304.09542": 1,
        "arxiv.org/abs": 2,
    },
    "A06": {
        "arxiv.org/abs/2411.04368": 3,
        "github.com/openai/simple-evals": 3,
        "openai.com/index/introducing-simpleqa": 3,
        "arxiv.org/abs": 2,
        "openai.com": 2,
    },
    "A07": {
        "huggingface.co/baai/bge-reranker-v2-m3": 3,
        "github.com/flagopen/flagembedding": 3,
        "arxiv.org/abs/2309.07597": 3,
        "huggingface.co": 2,
        "github.com/janpow77/reranker-service": 1,
    },
    "A08": {
        "arxiv.org/abs/2107.05720": 3,
        "arxiv.org/abs/2205.09707": 3,
        "github.com/naver/splade": 3,
        "splade.dev": 1,
        "arxiv.org/abs": 2,
    },
    "A09": {
        "arxiv.org/abs/2104.08663": 3,
        "arxiv.org/abs/2112.01488": 3,
        "arxiv.org/abs/2103.04831": 3,
        "arxiv.org/abs": 2,
    },
    "A10": {
        "huggingface.co/qwen/qwen3-embedding-0.6b": 3,
        "arxiv.org/abs/2506.05176": 3,
        "github.com/qwenlm/qwen3-embedding": 3,
        "huggingface.co": 2,
        "hf-mirror.com/qwen": 2,
    },
    # ---- entity ----
    "E01": {
        "arxiv.org/abs/2107.05720": 3,
        "en.wikipedia.org/wiki/splade": 3,
        "github.com/naver/splade": 3,
        "splade.dev": 1,
        "arxiv.org/abs": 2,
    },
    "E02": {
        "commoncrawl.org": 3,
        "commoncrawl.org/overview": 3,
        "index.commoncrawl.org": 3,
        "commoncrawl.org/latest-crawl": 3,
        "index.commoncrawl.org/collinfo": 3,
        "npmjs.com/package/commoncrawl-mcp": 1,
        "github.com/commoncrawl/cc-index-table": 2,
        "github.com/commoncrawl": 2,
        "commonapp.org": 0,
    },
    "E03": {
        "docs.openalex.org": 3,
        "openalex.org": 3,
        "api.openalex.org": 3,
        "github.com/open-free-llm-api/awesome-freellm-apis": 0,
        "github.com/ourresearch/openalex": 2,
    },
    "E04": {
        "api.stackexchange.com/docs": 3,
        "api.stackexchange.com/2.3/info": 3,
        "stackapps.com": 2,
        "stackoverflow.com": 1,
    },
    "E05": {
        "api.search.brave.com": 3,
        "brave.com/search/api": 3,
        "api-dashboard.search.brave.com": 3,
        "brave.com": 2,
        "brave.com/search-and-web-discovery": 2,
        "brave-apps.com": 0,
    },
    "E06": {
        "docs.github.com/en/rest/search/search": 3,
        "docs.github.com/en/authentication": 3,
        "docs.github.com/en/rest/using-the-rest-api/rate-limits": 3,
        "docs.github.com": 2,
        "github.com": 1,
    },
    "E07": {
        "registry.npmjs.org/-/v1/search": 3,
        "docs.npmjs.com/about-the-public-npm-registry": 3,
        "github.com/npm/registry/blob/master/docs": 3,
        "npmjs.com": 2,
        "github.com/npm/registry": 2,
        "github.com/ropensci/npi": 0,
    },
    "E08": {
        "hn.algolia.com/api": 3,
        "hn.algolia.com/api/v1/search_by_date": 3,
        "github.com/algolia/hn-search": 3,
        "hn.algolia.com": 2,
        "npmjs.com/package/@memlab/api": 0,
        "baike.baidu.com": 0,
    },
    "E09": {
        "info.arxiv.org/help/api/user-manual": 3,
        "export.arxiv.org/api/query": 3,
        "arxiv.org/help/api": 3,
        "arxiv.org": 2,
        "doi.org/10.63485": 0,
    },
    "E10": {
        "ncbi.nlm.nih.gov/books/nbk25497": 3,
        "eutils.ncbi.nlm.nih.gov": 3,
        "ncbi.nlm.nih.gov/pmc/tools/developers": 3,
        "ncbi.nlm.nih.gov": 2,
    },
    # ---- news ----
    "N01": {
        "index.commoncrawl.org/collinfo": 3,
        "commoncrawl.org/latest-crawl": 3,
        "commoncrawl.org": 2,
    },
    "N02": {
        "tavily.com": 3,
        "docs.tavily.com": 2,
        "nebius.com": 2,
        "news.google.com": 1,
    },
    "N03": {
        "github.com/benbusby/whoogle-search": 3,
        "github.com/benbusby/whoogle-search/issues": 3,
        "github.com/benbusby/whoogle-search/releases": 3,
    },
    "N04": {
        "jina.ai": 3,
        "elastic.co": 2,
        "github.com/jina-ai": 2,
        "openai.com": 0,
    },
    "N05": {
        "exa.ai": 3,
        "techcrunch.com": 2,
        "crunchbase.com/organization/exa-labs": 3,
        "cnbc.com": 0,
    },
    "N06": {
        "api.gdeltproject.org/api/v2/doc": 3,
        "blog.gdeltproject.org": 3,
        "gdeltproject.org": 2,
    },
    "N07": {
        "github.com/unclecode/crawl4ai/releases": 3,
        "github.com/unclecode/crawl4ai": 3,
        "crawl4ai.org": 2,
        "docs.crawl4ai.com": 2,
        "kubernetes.io": 0,
    },
    "N08": {
        "firecrawl.dev": 3,
        "docs.firecrawl.dev": 2,
        "github.com/firecrawl/firecrawl": 2,
        "github.com/seetaface6open": 0,
    },
    "N09": {
        "github.com/itzcrazykns/vane": 3,
        "github.com/itzcrazykns/perplexica": 3,
        "perplexica.com": 2,
    },
    "N10": {
        "opensearch.org": 3,
        "linuxfoundation.org": 2,
        "github.com/opensearch-project": 2,
    },
    # ---- agent ----
    "G01": {
        "opencode.ai/docs/mcp": 3,
        "opencode.ai/docs": 2,
        "opencode.ai": 2,
        "github.com/anomalyco/opencode": 2,
    },
    "G02": {
        "docs.python.org/3/library/asyncio-task.html": 3,
        "docs.python.org/3/library/asyncio-task": 3,
        "docs.python.org/3/library/asyncio": 2,
        "github.com/python/cpython": 2,
    },
    "G03": {
        "sqlite.org/wal": 3,
        "sqlite.org/pragma": 3,
        "sqlite.org": 2,
    },
    "G04": {
        "github.com/modelcontextprotocol/python-sdk": 3,
        "modelcontextprotocol.io": 2,
        "pypi.org/project/mcp": 3,
        "npmjs.com/package/@modelcontextprotocol/sdk": 2,  # 同项目的 JS SDK，生态高度相关
        "github.com/modelcontextprotocol": 2,
        "github.com/mrexodia/zeromcp": 1,
        "github.com/itzkrishop/create-mc-server": 0,
    },
    "G05": {
        "github.com/github/github-mcp-server": 3,
        "github.com/github/github-mcp-server/blob": 3,
        "docs.github.com/en/rest/issues/issues": 3,
        "github.com": 1,
        "github.com/mrexodia/zeromcp": 0,
    },
    "G06": {
        "mcp.exa.ai/mcp": 3,
        "exa.ai/docs/get-started/exa-mcp": 3,
        "exa.ai": 2,
        "github.com/exa-labs/exa-mcp-server": 2,
        "npmjs.com/package/mcp-server-zapsign": 0,
    },
    "G07": {
        "docs.tavily.com/documentation/api-reference/endpoint/search": 3,
        "docs.tavily.com": 2,
        "tavily.com": 2,
        "npmjs.com/package/tavily-mcp": 1,   # 生态相关但不是 API 文档
    },
    "G08": {
        "api.search.brave.com/res/v1/web/search": 3,
        "api-dashboard.search.brave.com/app/documentation/web-search": 3,
        "api.search.brave.com": 2,
        "brave.com/search-and-web-discovery": 1,
    },
    "G09": {
        "index.commoncrawl.org": 3,
        "commoncrawl.org": 2,
        "github.com/commoncrawl/cc-index-table": 2,
        "github.com/commoncrawl": 2,
        "npmjs.com/package/commoncrawl-mcp": 1,
        "github.com/trivio/common_crawl_index": 1,
    },
    "G10": {
        "github.com/firecrawl/firecrawl": 3,
        "docs.firecrawl.dev": 2,
        "firecrawl.dev": 2,
        "docs.docker.com/compose/gettingstarted": 1,  # 讲 compose 但不是 firecrawl 自托管
        "awesome-selfhosted.net": 1,
    },
}


def main() -> None:
    data = json.loads(Q.read_text(encoding="utf-8"))
    n = 0
    for q in data["queries"]:
        ann = ANNOTATIONS.get(q["id"])
        if ann:
            q["relevant"] = ann
            n += 1
    data["fields"]["relevant"] = "人工分级标注 {url_pattern: grade 0–3}（P2 修复：取代纯域名匹配）"
    Q.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"annotated {n}/{len(data['queries'])} queries → {Q}")


if __name__ == "__main__":
    main()
