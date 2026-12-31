"""P0 实验 2g：四个 ONNX 模型的排序质量对比（CPU）。

用评测集里的真实查询 + 构造的候选池（相关 + 干扰），看各模型能否把相关文档排到前面。
指标：MRR（首个相关结果的倒数排名）、Recall@3。

用法：.venv/Scripts/python lumen/experiments/onnx_rank_bench.py
"""
import os
import time
import numpy as np

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from fastembed import TextEmbedding

# (查询, 相关文档列表, 干扰文档列表)
CASES = [
    {
        "q": "我在 Python 里用 asyncio 等一个任务，超时之后想把底层的协程安全地取消掉，应该用哪个 API？",
        "relevant": [
            "asyncio.wait_for(aw, timeout) will cancel the inner task if the timeout expires and raise TimeoutError. asyncio.timeout() is an async context manager with the same behaviour.",
            "To cancel a running Task, use task.cancel(). The task will raise CancelledError at the next await point, allowing cleanup in finally blocks.",
        ],
        "distractors": [
            "The Rust tokio runtime provides tokio::time::timeout which returns Elapsed when the deadline passes.",
            "A classic French recipe for coq au vin marinates chicken in red wine for several hours.",
            "SQLite write-ahead logging checkpoint behaviour is controlled by wal_autocheckpoint.",
            "React useEffect cleanup functions run when the component unmounts.",
        ],
    },
    {
        "q": "how do I make a Rust async task stop running after a deadline",
        "relevant": [
            "tokio::time::timeout(Duration::from_secs(30), future).await returns Err(Elapsed) if the future does not complete before the deadline.",
            "Use tokio::select! to race a future against a sleep; the losing branch is dropped and its future is cancelled.",
        ],
        "distractors": [
            "asyncio.wait_for in Python cancels the inner task on timeout and raises TimeoutError.",
            "Docker containers with PID 1 Node processes do not receive SIGTERM unless an init process forwards it.",
            "PostgreSQL EXPLAIN showing Seq Scan often means table statistics are stale; run ANALYZE.",
        ],
    },
    {
        "q": "为什么我的 Docker 容器里的 Node 进程收不到 SIGTERM 信号，优雅退出不生效",
        "relevant": [
            "When a container's PID 1 is your Node process, it does not receive SIGTERM from docker stop unless it handles it explicitly. Use --init or tini to forward signals.",
            "Node.js process.on('SIGTERM') handlers allow graceful shutdown, but only if the signal reaches the process; a shell wrapper like sh -c will swallow it.",
        ],
        "distractors": [
            "tokio::time::timeout returns Elapsed when the deadline passes.",
            "React useEffect cleanup runs on unmount; use AbortController to cancel fetch.",
            "git filter-repo removes a file from all historical commits.",
        ],
    },
    {
        "q": "sqlite wal mode checkpoint 怎么配置才能避免 wal 文件无限增长",
        "relevant": [
            "PRAGMA wal_autocheckpoint=N sets the number of WAL pages that trigger an automatic checkpoint (default 1000). PRAGMA journal_size_limit caps the WAL file size after checkpoint.",
            "A TRUNCATE checkpoint resets the WAL file to zero bytes; PASSIVE checkpoints run without blocking readers but may leave the WAL large.",
        ],
        "distractors": [
            "asyncio.timeout() is a context manager added in Python 3.11.",
            "Common Crawl publishes monthly WARC files with a CDXJ index server.",
            "HTTP 412 Precondition Failed is returned when If-Match does not match the current ETag.",
        ],
    },
    {
        "q": "which open source search engines build their own index instead of aggregating other engines",
        "relevant": [
            "YaCy is a decentralized peer-to-peer web search engine where each node crawls and indexes independently, sharing the index via DHT.",
            "SearXNG is a metasearch engine that aggregates results from other engines without maintaining its own index of the web.",
        ],
        "distractors": [
            "DuckDuckGo Instant Answer API returns only zero-click information, not web results.",
            "FastEmbed uses ONNX Runtime to run embedding models on CPU with low latency.",
            "Tantivy is a Rust full-text search library with Lucene-compatible BM25 scoring.",
        ],
    },
    {
        "q": "how to remove a file from git history completely",
        "relevant": [
            "git filter-repo --path secrets.env --invert-paths rewrites history to remove the file from every commit.",
            "git filter-branch --index-filter 'git rm --cached --ignore-unmatch file' is the legacy approach; it is slow and error-prone on large repos.",
        ],
        "distractors": [
            "tokio::select! races a future against a sleep to implement cancellation.",
            "PRAGMA wal_autocheckpoint controls SQLite WAL checkpoint frequency.",
            "Docker --init adds a tiny init process to forward signals to PID 1.",
        ],
    },
]


def rank_bench(model_name: str, label: str) -> dict:
    m = TextEmbedding(model_name=model_name, providers=["CPUExecutionProvider"])
    mrr, r3, lat = [], [], []
    for c in CASES:
        docs = c["relevant"] + c["distractors"]
        n_rel = len(c["relevant"])
        t0 = time.perf_counter()
        qv = list(m.embed([c["q"]]))[0]
        dvs = list(m.embed(docs))
        lat.append((time.perf_counter() - t0) * 1000)
        scores = [float(np.dot(qv, d) / (np.linalg.norm(qv) * np.linalg.norm(d))) for d in dvs]
        order = np.argsort(scores)[::-1]
        first_rel = next(i for i, idx in enumerate(order) if idx < n_rel)
        mrr.append(1.0 / (first_rel + 1))
        r3.append(sum(1 for idx in order[:3] if idx < n_rel) / n_rel)
    return {"label": label, "mrr": np.mean(mrr), "r3": np.mean(r3), "ms": np.mean(lat)}


if __name__ == "__main__":
    print(f"{'model':<24} {'MRR':>6} {'R@3':>6} {'query+6docs':>12}")
    for name, label in [
        ("BAAI/bge-small-en-v1.5", "bge-small-en"),
        ("BAAI/bge-small-zh-v1.5", "bge-small-zh"),
        ("BAAI/bge-base-en-v1.5", "bge-base-en"),
        ("intfloat/multilingual-e5-large", "m-e5-large"),
    ]:
        r = rank_bench(name, label)
        print(f"{r['label']:<24} {r['mrr']:>6.3f} {r['r3']:>6.3f} {r['ms']:>10.0f}ms")
