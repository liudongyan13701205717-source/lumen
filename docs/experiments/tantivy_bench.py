"""P0 实测：tantivy 百篇级建索引延迟（Windows + Python 3.15）。

设计里这是"估"的数字（10–100 ms），本脚本实测。
用法：python lumen/experiments/tantivy_bench.py
"""
import time
import tantivy

DOCS = [
    "async task timeout cancellation in python asyncio wait_for asyncio.timeout",
    "rust tokio time timeout select sleep cancellation",
    "docker node sigterm signal forwarding pid 1 tini init",
    "sqlite wal mode checkpoint autocheckpoint pragma truncate",
    "react useeffect cleanup abortcontroller fetch cancel",
    "kubernetes crashloopbackoff pod describe logs previous",
    "git filter-repo remove file from history",
    "http 412 precondition failed 409 conflict etag",
    "postgres explain seq scan analyze statistics index",
    "docker compose networking service name dns",
]

def bench(n_docs: int) -> dict:
    """建一个 n 篇文档的内存索引，返回建索引 + 搜索耗时。"""
    schema_builder = tantivy.SchemaBuilder()
    schema_builder.add_text_field("body", stored=True)
    schema = schema_builder.build()
    idx = tantivy.Index(schema)
    w = idx.writer()

    t0 = time.perf_counter()
    for i in range(n_docs):
        w.add_document(tantivy.Document(body=DOCS[i % len(DOCS)]))
    w.commit()
    t_index = time.perf_counter() - t0

    idx.reload()
    searcher = idx.searcher()

    t0 = time.perf_counter()
    q = idx.parse_query("asyncio timeout", ["body"])
    res = searcher.search(q, 10)
    t_search = time.perf_counter() - t0

    return {
        "n_docs": n_docs,
        "index_ms": round(t_index * 1000, 2),
        "search_ms": round(t_search * 1000, 2),
        "hits": res.count,
    }


if __name__ == "__main__":
    print(f"tantivy {tantivy.__version__}")
    print(f"{'docs':>6} {'index_ms':>10} {'search_ms':>10} {'hits':>6}")
    for n in (10, 50, 100, 300, 1000):
        r = bench(n)
        print(f"{r['n_docs']:>6} {r['index_ms']:>10.2f} {r['search_ms']:>10.2f} {r['hits']:>6}")
