"""P0 实验 4b：规则改写 vs LLM 改写 —— 延迟 + 改写结果对比。

基线（Qwen3-1.7B Q8, llama.cpp）：
  GPU: p50 646 ms   CPU: p50 27,867 ms

用法：.venv/Scripts/python lumen/experiments/rewrite_rules_bench.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lumen.retrieve.rewrite.rules import RuleRewriter  # noqa: E402

QUERIES = [
    "我在 Python 里用 asyncio 等一个任务，超时之后想把底层的协程安全地取消掉，应该用哪个 API？",
    "为什么我的 Docker 容器里的 Node 进程收不到 SIGTERM 信号，优雅退出不生效",
    "Which open source search engines index their own web crawl instead of aggregating other engines",
    "sqlite wal mode checkpoint 怎么配置才能避免 wal 文件无限增长",
    "how does HTTP 412 Precondition Failed differ from 409 Conflict in a REST API",
    "react useEffect cleanup function 什么时候执行，组件卸载时怎么取消 fetch 请求",
    "git 怎么把一个文件从历史提交里彻底删除，包括之前的版本",
    "postgres 为什么我的查询没走索引，EXPLAIN 显示 Seq Scan",
]

# LLM 改写的实测结果（GPU，从 rewrite_bench.mjs 输出抄录），用于对比质量
LLM_REWRITES = {
    0: ["I want to cancel a coroutine safely in the underlying layer when using asyncio and it exceeds the timeout, which API should I use?",
        "how to safely cancel a coroutine in the underlying layer when using asyncio and it exceeds the timeout?"],
    1: ["Why doesn't my Docker container's Node process receive the SIGTERM signal and how to make it gracefully exit?",
        "why does my Docker container's Node process not receive SIGTERM signal and why isn't it exiting gracefully?"],
    3: ["how to configure sqlite wal mode checkpoint to avoid wal file growing infinitely?",
        "what is the way to configure sqlite wal mode checkpoint to prevent wal file from growing infinitely?"],
}

if __name__ == "__main__":
    rw = RuleRewriter()
    lat = []
    print(f"{'ms':>5}  query → rewrites\n")
    for i, q in enumerate(QUERIES):
        # 预热一次
        rw.rewrite(q)
        t0 = time.perf_counter()
        rs = rw.rewrite(q)
        lat.append((time.perf_counter() - t0) * 1000)
        print(f"{lat[-1]:>5.2f}  {q[:60]}")
        for r in rs:
            print(f"       [{r.perspective:<13}] {r.text}")
        print(f"       entities: {rs[0].entities if rs else []}")
        if i in LLM_REWRITES:
            print(f"       (LLM GPU 646ms) {LLM_REWRITES[i][0][:80]}...")
        print()
    lat.sort()
    print(f"== rule rewriter: p50={lat[len(lat)//2]:.2f}ms  max={lat[-1]:.2f}ms  (LLM GPU p50=646ms, CPU p50=27867ms)")
