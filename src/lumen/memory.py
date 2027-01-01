"""查询记忆（Query Memory）：L1 精确缓存 + C2 语义缓存，本地持久化。

设计 §4.3.6。命中语义缓存时跳过召回和抓取，直接用上次的候选页重排 → 热查询 ~0.3 s。

- C1 精确：SHA-256(规范化查询) → 结果。TTL 1 h。
- C2 语义：查询嵌入 → 暴力余弦（≤ 200 条不需要 ANN）→ 余弦 ≥ 0.90 且意图相同 → 复用结果。TTL 7 天。
- 只存成功查询（结果 ≥ 3 条）；原子写（temp + replace）；上限 200 条（LRU 驱逐）。
- 关闭方式：LUMEN_MEMORY=0（隐私）。

语义阈值 0.90 偏保守：宁可重查一次，不给错结果。
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

TTL_EXACT_S = 3600
TTL_SEMANTIC_S = 7 * 86400
MAX_ENTRIES = 200
SEMANTIC_THRESHOLD = 0.90


def _store_dir() -> Path:
    d = Path(os.environ.get("LUMEN_DATA_DIR", Path(__file__).resolve().parents[3] / "data")) / "memory"
    d.mkdir(parents=True, exist_ok=True)
    return d


def enabled() -> bool:
    return os.environ.get("LUMEN_MEMORY", "1") != "0"


def _norm_query(q: str) -> str:
    return " ".join((q or "").lower().split())


class QueryMemory:
    """进程级单例（pipeline 里用 module-level 缓存）。"""

    def __init__(self) -> None:
        self._dir = _store_dir()
        self._file = self._dir / "memory.json"
        self._vec_file = self._dir / "memory_vectors.npy"
        self._entries: list[dict] = []      # [{q, qnorm, intent, ts, results:[{url,title,source,excerpt,text}]}]
        self._vectors: np.ndarray | None = None
        self._load()

    # ---- 持久化 ----
    def _load(self) -> None:
        try:
            if self._file.exists():
                data = json.loads(self._file.read_text(encoding="utf-8"))
                self._entries = data.get("entries", [])
            if self._vec_file.exists():
                self._vectors = np.load(self._vec_file)
                if self._vectors.shape[0] != len(self._entries):
                    self._vectors = None  # 错位就丢弃向量，只留精确缓存
        except Exception:  # noqa: BLE001
            self._entries, self._vectors = [], None

    def _save(self) -> None:
        try:
            tmp = tempfile.NamedTemporaryFile("w", delete=False, dir=self._dir, suffix=".tmp", encoding="utf-8")
            json.dump({"entries": self._entries}, tmp, ensure_ascii=False)
            tmp.close()
            os.replace(tmp.name, self._file)  # 原子写
            if self._vectors is not None and len(self._entries) == self._vectors.shape[0]:
                np.save(self._vec_file, self._vectors)
        except Exception:  # noqa: BLE001
            pass

    # ---- 查询 ----
    @staticmethod
    def exact_key(q: str) -> str:
        return hashlib.sha256(_norm_query(q).encode()).hexdigest()[:24]

    def lookup_exact(self, q: str) -> dict | None:
        k = self.exact_key(q)
        now = time.time()
        for e in reversed(self._entries):  # 新的在后
            if e.get("key") == k:
                if now - e["ts"] <= TTL_EXACT_S:
                    return e
                break
        return None

    def lookup_semantic(self, qvec: np.ndarray, intent: str | None) -> dict | None:
        if self._vectors is None or not len(self._entries):
            return None
        now = time.time()
        v = qvec / (np.linalg.norm(qvec) or 1)
        sims = self._vectors @ v
        order = np.argsort(-sims)
        for i in order[:5]:
            e = self._entries[int(i)]
            if now - e["ts"] > TTL_SEMANTIC_S:
                continue
            if intent and e.get("intent") and e["intent"] != intent:
                continue
            if float(sims[i]) >= SEMANTIC_THRESHOLD:
                return e
        return None

    # ---- 写入 ----
    def store(self, q: str, qvec: np.ndarray, intent: str | None, results: list[dict]) -> None:
        if not enabled() or len(results) < 3:
            return  # 只缓存成功查询（设计：失败/空结果不入缓存）
        k = self.exact_key(q)
        now = time.time()
        # 同查询覆盖
        self._entries = [e for e in self._entries if e.get("key") != k]
        entry = {"key": k, "q": q, "qnorm": _norm_query(q), "intent": intent or "", "ts": now, "results": results}
        self._entries.append(entry)
        v = qvec / (np.linalg.norm(qvec) or 1)
        # 同 key 覆盖：先删旧条目和对应向量行，保持对齐
        idx = next((i for i, e in enumerate(self._entries) if e.get("key") == k), None)
        if idx is not None:
            del self._entries[idx]
            if self._vectors is not None and self._vectors.shape[0] == len(self._entries) + 1:
                self._vectors = np.delete(self._vectors, idx, axis=0)
        self._entries.append(entry)
        if self._vectors is None or self._vectors.shape[0] != len(self._entries) - 1:
            self._vectors = v.reshape(1, -1)  # 错位（载入失败/历史损坏）→ 重建，只有新向量
        else:
            self._vectors = np.vstack([self._vectors, v.reshape(1, -1)])
        # LRU 驱逐
        while len(self._entries) > MAX_ENTRIES:
            self._entries.pop(0)
            self._vectors = self._vectors[1:]
        self._save()
