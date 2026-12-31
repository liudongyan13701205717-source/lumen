"""评测：Lumen vs Bing 原句直搜，nDCG@10 / MRR / Recall@10。

P0 验收：50 条上 nDCG@10 > Bing 原句。本脚本先跑前 N 条（默认 10）。

用法：.venv/Scripts/python -m lumen.eval.run_eval [--n 10] [--no-bing]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent


# ---------------- 评分 ----------------

def _norm_url(u: str) -> str:
    u = unquote(u.strip().lower())
    u = re.sub(r"^https?://(www\.)?", "", u)
    u = re.sub(r"[#?].*$", "", u)
    return u.rstrip("/")


def _host(u: str) -> str:
    return _norm_url(u).split("/")[0]


def relevance(result_url: str, ideal_urls: list[str]) -> int:
    """3 = 精确 URL / 前缀匹配；2 = 同域名；0 = 无关。"""
    r = _norm_url(result_url)
    for iu in ideal_urls:
        ideal = _norm_url(iu)
        if r == ideal or r.startswith(ideal) or ideal.startswith(r and r + "/"):
            return 3
    for iu in ideal_urls:
        if _host(iu) == _host(r):
            return 2
    return 0


def ndcg_at_k(results: list[str], ideal: list[str], k: int = 10) -> float:
    """nDCG@k。gain = relevance（0/2/3），discount = 1/log2(rank+1)。
    IDCG：理想情况下 len(ideal) 个结果全在最前面，每个 gain=3。"""
    dcg = sum(relevance(u, ideal) / math.log2(i + 2) for i, u in enumerate(results[:k]))
    idcg = sum(3 / math.log2(i + 2) for i in range(min(len(ideal), k)))
    return min(1.0, dcg / idcg) if idcg > 0 else 0.0


def mrr(results: list[str], ideal: list[str], k: int = 10) -> float:
    for i, u in enumerate(results[:k]):
        if relevance(u, ideal) >= 2:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(results: list[str], ideal: list[str], k: int = 10) -> float:
    hit = sum(1 for u in results[:k] if relevance(u, ideal) >= 2)
    return min(1.0, hit / max(1, len(ideal)))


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
        row = {
            "id": qd["id"], "category": cat, "query": q,
            "lumen_ndcg10": ndcg_at_k(lumen_urls, ideal), "lumen_mrr": mrr(lumen_urls, ideal), "lumen_recall10": recall_at_k(lumen_urls, ideal),
            "bing_ndcg10": ndcg_at_k(b_urls, ideal), "bing_mrr": mrr(b_urls, ideal), "bing_recall10": recall_at_k(b_urls, ideal),
            "lumen_ms": round(l_ms), "lumen_total_ms": round(res.timing.get("total_ms", 0)),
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
    print("\n" + "=" * 60)
    print(f"{'':<8}{'nDCG@10':>10}{'MRR':>8}{'Recall@10':>11}{'p50 ms':>9}")
    print(f"{'Lumen':<8}{summary['lumen']['ndcg10']:>10.3f}{summary['lumen']['mrr']:>8.3f}{summary['lumen']['recall10']:>11.3f}{summary['lumen']['p50_ms']:>9}")
    if not args.no_bing:
        print(f"{'Bing':<8}{summary['bing']['ndcg10']:>10.3f}{summary['bing']['mrr']:>8.3f}{summary['bing']['recall10']:>11.3f}")
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved → {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
