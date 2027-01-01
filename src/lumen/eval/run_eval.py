"""评测：Lumen vs Bing 原句直搜，nDCG@10 / MRR / Recall@10。

P0 验收：50 条上 nDCG@10 > Bing 原句。本脚本先跑前 N 条（默认 10）。

用法：.venv/Scripts/python -m lumen.eval.run_eval [--n 10] [--no-bing]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent

from lumen.eval.scoring import mrr, ndcg_at_k, recall_at_k  # noqa: E402


# ---------------- Bing 基线 ----------------

def bing_search(query: str, count: int = 10) -> list[str]:
    """调用本机 bing-search MCP 的 search()（已验证可用），只返回 URL 列表。"""
    try:
        sys.path.insert(0, r"C:\Users\Fisher\.local\mcp\bing-rss-search")
        from bing_search import search  # type: ignore
        return [r.get("link") or r.get("url") or "" for r in search(query, count)][:count]
    except Exception as e:  # noqa: BLE001
        print(f"  bing failed: {type(e).__name__}: {e}", file=sys.stderr)
        return []


# ---------------- 主流程 ----------------

async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--no-bing", action="store_true")
    ap.add_argument("--queries", default=str(HERE / "queries_v0.json"))
    ap.add_argument("--out", default=str(HERE / "results_p0.json"))
    args = ap.parse_args()

    data = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    queries = data["queries"][: args.n]

    from lumen.pipeline import run_pipeline

    rows = []
    for qd in queries:
        q, ideal, cat = qd["query"], qd["ideal_top5"], qd["category"]
        print(f"\n=== {qd['id']} [{cat}] {q[:60]}")
        t0 = time.perf_counter()
        res = await run_pipeline(q, top_k=10, verbose=False)
        lumen_urls = [c.url for c in res.results]
        l_ms = (time.perf_counter() - t0) * 1000
        b_urls = [] if args.no_bing else bing_search(q)
        rel = qd.get("relevant")
        row = {
            "id": qd["id"], "category": cat, "query": q,
            "lumen_ndcg10": ndcg_at_k(lumen_urls, ideal, 10, rel), "lumen_mrr": mrr(lumen_urls, ideal, 10, rel), "lumen_recall10": recall_at_k(lumen_urls, ideal, 10, rel),
            "bing_ndcg10": ndcg_at_k(b_urls, ideal, 10, rel), "bing_mrr": mrr(b_urls, ideal, 10, rel), "bing_recall10": recall_at_k(b_urls, ideal, 10, rel),
            "lumen_ms": round(l_ms), "lumen_total_ms": round(res.timing.get("total_ms", 0)),
            "lumen_top10": lumen_urls, "bing_top10": b_urls,
            "lumen_top3": [f"{u[:60]}" for u in lumen_urls[:3]],
            "bing_top3": [f"{u[:60]}" for u in b_urls[:3]],
            "lumen_timing": {k: round(v) for k, v in res.timing.items()},
            "lumen_diag": res.diag,
        }
        rows.append(row)
        print(f"  Lumen nDCG={row['lumen_ndcg10']:.3f} MRR={row['lumen_mrr']:.3f} R@10={row['lumen_recall10']:.3f}  ({row['lumen_total_ms']} ms)  top: {row['lumen_top3'][0] if row['lumen_top3'] else '-'}")
        if not args.no_bing:
            print(f"  Bing   nDCG={row['bing_ndcg10']:.3f} MRR={row['bing_mrr']:.3f} R@10={row['bing_recall10']:.3f}  top: {row['bing_top3'][0] if row['bing_top3'] else '-'}")

    # 汇总
    def avg(k: str) -> float:
        return sum(r[k] for r in rows) / len(rows)

    summary = {
        "n": len(rows),
        "lumen": {"ndcg10": avg("lumen_ndcg10"), "mrr": avg("lumen_mrr"), "recall10": avg("lumen_recall10"), "p50_ms": sorted(r["lumen_total_ms"] for r in rows)[len(rows) // 2]},
        "bing": {"ndcg10": avg("bing_ndcg10"), "mrr": avg("bing_mrr"), "recall10": avg("bing_recall10")},
    }
    # 先落盘再打印——打印管道（GBK/挂起）不能挡住结果保存
    # default=float：numpy 标量（np.float32/64）自动转 Python float，否则 dumps 抛 TypeError
    out_path = Path(args.out)
    out_path.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("\n" + "=" * 60)
    print(f"{'':<8}{'nDCG@10':>10}{'MRR':>8}{'Recall@10':>11}{'p50 ms':>9}")
    print(f"{'Lumen':<8}{summary['lumen']['ndcg10']:>10.3f}{summary['lumen']['mrr']:>8.3f}{summary['lumen']['recall10']:>11.3f}{summary['lumen']['p50_ms']:>9}")
    if not args.no_bing:
        print(f"{'Bing':<8}{summary['bing']['ndcg10']:>10.3f}{summary['bing']['mrr']:>8.3f}{summary['bing']['recall10']:>11.3f}")

    from collections import defaultdict
    bycat = defaultdict(lambda: [0.0, 0.0, 0])
    for r in rows:
        bycat[r["category"]][0] += r["lumen_ndcg10"]
        bycat[r["category"]][1] += r["bing_ndcg10"]
        bycat[r["category"]][2] += 1
    print("\nby category (nDCG@10):")
    for c, (l, b, n) in sorted(bycat.items()):
        mark = "win " if l > b else "lose"
        print(f"  [{mark}] {c:<10} Lumen {l / n:.3f}  Bing {b / n:.3f}  (n={n})")
    trig = sum(1 for r in rows if r.get("lumen_diag", {}).get("research"))
    if trig:
        print(f"\nresearch loop: fired {trig}/{len(rows)}")
    print(f"saved → {args.out}")
    # 评测是批处理 CLI：ONNX/jieba 的非守护线程偶发在解释器收尾时挂起（实测 n=50 挂、n=2 不挂），
    # 文件已落盘，直接硬退出，不等 atexit。
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    import sys as _sys
    try:
        _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        _sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    asyncio.run(main())
