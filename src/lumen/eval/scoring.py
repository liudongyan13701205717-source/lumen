"""评测评分：分级相关性 + 标准 nDCG。

评分规则（graded relevance，每条查询在 queries_v0.json 的 `relevant` 字典里标注）：
  grade 3 — 权威精确页（ideal_top5 里的 URL 或其子路径）
  grade 2 — 官方同站其他页（同 registered domain）
  grade 1 — 生态相关：npm/PyPI/crates 包页、GitHub 上该项目的仓库、同技术的知名第三方页
  grade 0 — 无关

`relevant` 字典的 key 是 URL 模式（前缀匹配，去 scheme/www/query/fragment），value 是 grade。
没有标注的查询退化为旧的域名规则（grade 2 同域名）。
"""
from __future__ import annotations

import math
import re
from urllib.parse import unquote

# 已知的"生态等价"映射：这些域名上的 <name> 页面等价于项目官网
PKG_SITES = {
    "npmjs.com/package/": "npm",
    "pypi.org/project/": "pypi",
    "crates.io/crates/": "crates",
    "docs.rs/": "docsrs",
    "hub.docker.com/r/": "dockerhub",
    "github.com/": "github",
}


def norm_url(u: str) -> str:
    u = unquote(u.strip().lower())
    u = re.sub(r"^https?://(www\.)?", "", u)
    u = re.sub(r"[#?].*$", "", u)
    return u.rstrip("/")


def host(u: str) -> str:
    return norm_url(u).split("/")[0]


def registered_domain(h: str) -> str:
    """a.b.python.org → python.org；docs.docker.com → docker.com；simple.com → simple.com"""
    parts = h.split(".")
    if len(parts) <= 2:
        return h
    # 常见二级后缀
    if parts[-2] in ("co", "com", "org", "net", "gov", "edu") and parts[-1] in ("uk", "cn", "jp", "au", "br", "in"):
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def relevance(result_url: str, ideal_urls: list[str], relevant: dict | None = None) -> int:
    r = norm_url(result_url)
    # 1. 显式标注（前缀匹配，取最长匹配的 grade）
    if relevant:
        best, best_len = 0, -1
        for pat, g in relevant.items():
            p = norm_url(pat)
            if (r == p or r.startswith(p + "/") or r.startswith(p) and len(p) > 8) and len(p) > best_len:
                best, best_len = int(g), len(p)
        if best:
            return best
    # 2. 精确/前缀匹配 ideal
    for iu in ideal_urls:
        ideal = norm_url(iu)
        if r == ideal or r.startswith((ideal + "/", ideal)):
            return 3
    # 3. 官方同站（registered domain 相同）
    rd = registered_domain(host(r))
    for iu in ideal_urls:
        if registered_domain(host(iu)) == rd:
            return 2
    # 4. 生态相关：包页 / 仓库页 的名字出现在 ideal URL 或 ideal 域名里
    for prefix in PKG_SITES:
        if r.startswith(prefix):
            seg = r[len(prefix):].split("/")[0].split("@")[-1]
            for iu in ideal_urls:
                ih = host(iu)
                if seg and (seg in ih or seg.replace("-", "") in ih.replace("-", "") or seg in norm_url(iu)):
                    return 1
    return 0


def ndcg_at_k(results: list[str], ideal: list[str], k: int = 10, relevant: dict | None = None) -> float:
    """标准 nDCG@k（分级增益）。IDCG = 理想排序的增益：
    所有 grade ≥ 2 的标注 + ideal URL（grade 3），按增益降序填满前 k 位。
    grade 1（生态页，"有则更好"）不进理想排序——它们不是理想答案的组成部分。"""
    gains = [relevance(u, ideal, relevant) for u in results[:k]]
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
    ideal_gains = sorted({3} | ({int(g) for g in relevant.values() if int(g) >= 2} if relevant else set()), reverse=True)
    ideal_gains = (ideal_gains + [0] * k)[:k]  # 每篇相关文档只出现一次，其余位置补 0
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal_gains))
    # 域名匹配可产生多于理想数的 grade-2 结果（同站无限页），DCG 可能超 IDCG → 钳到 1
    return min(1.0, dcg / idcg) if idcg > 0 else 0.0


def mrr(results: list[str], ideal: list[str], k: int = 10, relevant: dict | None = None, min_grade: int = 2) -> float:
    for i, u in enumerate(results[:k]):
        if relevance(u, ideal, relevant) >= min_grade:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(results: list[str], ideal: list[str], k: int = 10, relevant: dict | None = None, min_grade: int = 2) -> float:
    hit = sum(1 for u in results[:k] if relevance(u, ideal, relevant) >= min_grade)
    return min(1.0, hit / max(1, len(ideal)))
