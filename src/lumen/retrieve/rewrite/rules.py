"""规则改写器：零模型、< 5 ms、CPU 友好。

设计 §4.3.1 的改写器有 5 个视角（keyword / pseudo_doc / cross_lingual / specific / anchor）。
LLM 改写在 CPU 上要 28 秒（实测），这里用规则实现两个最关键的视角：
  - keyword:        jieba 中文分词 + 去停用词 + 保留技术词
  - cross_lingual:  中文核心术语→英文映射 + 英文实体

不做的事：pseudo_doc / specific / anchor 需要生成模型，留给慢路径（GPU 或 API）。

用法：from lumen.retrieve.rewrite.rules import RuleRewriter
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import jieba

jieba.setLogLevel(60)  # 不打加载日志（MCP 模式下 stdout 只能是协议消息）

# 中→英技术术语映射（按长度降序匹配，避免"搜索引擎"被"搜索"截断）
ZH_EN_TERMS = {
    "协程": "coroutine", "异步": "async", "超时": "timeout", "取消": "cancel",
    "信号": "signal", "优雅退出": "graceful shutdown", "容器": "container",
    "搜索引擎": "search engine", "全文检索": "full text search", "索引": "index",
    "向量": "vector embedding", "语义": "semantic", "重排": "rerank",
    "数据库": "database", "事务": "transaction", "锁": "lock",
    "配置": "configure", "文件": "file", "无限增长": "grow infinitely",
    "组件": "component", "卸载": "unmount", "请求": "request",
    "排查": "debug", "启动失败": "startup failure",
    "历史提交": "git history", "彻底删除": "remove purge",
    "区别": "difference", "冲突": "conflict", "查询": "query",
    "论文": "paper", "基准": "benchmark", "数据集": "dataset",
    "最新版本": "latest version", "免费": "free", "配额": "quota rate limit",
    "参数": "parameters", "维度": "dimensions", "延迟": "latency",
    "收购": "acquisition", "融资": "funding", "估值": "valuation",
    "停止维护": "discontinued archived", "进程": "process", "执行": "execute run",
}

# 中文停用词（jieba 分词后去掉）
STOPWORDS_ZH = {
    "我", "在", "里", "用", "一个", "之后", "想", "把", "底层", "的", "安全", "地", "应该", "哪个",
    "为什么", "我的", "不", "生效", "怎么", "才能", "避免", "什么", "是", "哪些", "有", "吗", "呢",
    "如何", "怎样", "可以", "需要", "求", "请问", "一下", "这个", "那个", "它", "他", "她",
    "等", "任务", "时", "候", "显示", "包括", "之前", "版本", "没", "走", "收不到", "不让",
    "要", "会", "能", "和", "与", "及", "或", "但", "还", "又", "都", "也", "就", "才", "再",
    "对", "从", "到", "向", "给", "让", "被", "把", "将", "比", "为", "以", "于",
}
STOPWORDS_EN = {"the", "a", "an", "i", "my", "me", "how", "do", "to", "in", "on", "with", "for", "of",
                "and", "or", "is", "are", "was", "were", "what", "which", "why", "when", "where",
                "should", "would", "could", "can", "does", "it", "its", "from", "by", "at", "after",
                "instead", "other", "than", "that", "this", "these", "those", "own", "their",
                "differ", "difference", "between", "make", "stop", "running", "receive", "exit",
                "not", "isn", "doesn", "don", "won", "did", "been", "being", "have", "has", "had"}

# 技术标识符模式：snake_case、camelCase（含大写）、kebab-case、带括号的函数调用、带点的路径
_TECH_ID = re.compile(r"\b(?:[a-z]+[A-Z][A-Za-z0-9]*|[a-zA-Z]+_[a-zA-Z0-9_]+|[a-zA-Z0-9]+-[a-zA-Z0-9\-]+|[a-z_]+\(\)|[a-zA-Z0-9\-]+\.[a-z]{2,}(?:/[^\s]*)?|\d+\.\d+(?:\.\d+)?(?:[a-z]\d+)?)\b")
# 全大写缩写（>= 2 字母），排除普通首字母大写词
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]{1,}\b")


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def _has_cjk(s: str) -> bool:
    return any(_is_cjk(c) for c in s)


# ---------------- 意图分类（规则版，v0）----------------
# 设计 §4.3.1：MiniLM + 逻辑回归是目标；P0 先用规则，50 条标注后再训。
_INTENT_PATTERNS = {
    "academic": [
        r"论文|paper|arxiv|benchmark|基准|数据集|dataset|研究|survey|综述|引用|citation|DOI|doi",
        r"MTEB|BEIR|ColBERT|SPLADE|HyDE|RRF|nDCG|Recall@",
    ],
    "news": [
        r"最新|latest|release|发布|融资|收购|估值|2026 年|2025 年|停止维护|announce",
    ],
    "entity": [
        r"什么是|what is|是什么|官网|official|配额|quota|限速|rate limit|免费吗|free tier",
    ],
    "tech": [
        r"\b(async|await|promise|thread|lock|timeout|socket|http|api|sdk|docker|k8s|kubernetes|git|sql|postgres|mysql|sqlite|redis|react|vue|node|python|rust|go|java|typescript|javascript)\b",
        r"报错|异常|exception|error|bug|崩溃|crash|部署|deploy|编译|compile|配置|install|安装|升级|upgrade|版本|version",
        r"怎么|如何|怎样|how (do|to|can)|why|为什么|排查|debug|fix|修复",
    ],
}


def classify_intent(query: str) -> tuple[str, float]:
    """规则意图分类。返回 (intent, confidence 0–1)。"""
    q = query.lower()
    scores = {}
    for intent, pats in _INTENT_PATTERNS.items():
        s = 0
        for p in pats:
            if re.search(p, q, re.I):
                s += 1
        scores[intent] = s
    best = max(scores, key=scores.get)
    total = sum(scores.values())
    conf = scores[best] / total if total else 0.0
    if scores[best] == 0:
        return "tech", 0.3  # 默认走 tech（Agent 场景最常见）
    return best, conf


@dataclass
class Rewrite:
    text: str
    perspective: str          # keyword | cross_lingual | source_query
    entities: list[str] = field(default_factory=list)


class RuleRewriter:
    """零模型改写器。

    产出三个视角：
      keyword      — 给 BM25 / 向量用，保留所有有意义词（可长）
      cross_lingual— 中文→英文术语版，给英文源和向量用（可长）
      source_query — 给外部关键词引擎（npm / HN / GitHub）用，**2–3 个核心词**
    """

    def rewrite(self, query: str) -> list[Rewrite]:
        entities = self._extract_entities(query)
        out: list[Rewrite] = []

        if _has_cjk(query):
            kw = self._keywords_zh(query)
            if kw:
                out.append(Rewrite(kw, "keyword", entities))
            en = self._to_english(query, entities)
            if en:
                out.append(Rewrite(en, "cross_lingual", entities))
        else:
            kw = self._keywords_en(query)
            if kw:
                out.append(Rewrite(kw, "keyword", entities))

        # 外部源查询：最短、最有辨识度
        sq = self._source_query(query, entities, out)
        if sq:
            out.insert(0, Rewrite(sq, "source_query", entities))  # 放第一位，召回层取 rewrites[0]

        seen, uniq = set(), []
        for r in out:
            if r.text not in seen:
                seen.add(r.text)
                uniq.append(r)
        return uniq

    def _source_query(self, query: str, entities: list[str], others: list[Rewrite]) -> str:
        """2–3 个核心词：实体优先，其次术语映射里的技术词，最后高频英文词。"""
        cand: list[str] = []
        # 1. 技术实体（asyncio / SIGTERM / useEffect / Docker）
        for e in entities:
            if len(e) >= 3 and not e.replace(".", "").isdigit():
                cand.append(e)
        # 2. 中文术语的英文映射（coroutine / timeout / graceful shutdown）
        for zh in sorted(ZH_EN_TERMS, key=len, reverse=True):
            if zh in query:
                for w in ZH_EN_TERMS[zh].split():
                    if w not in STOPWORDS_EN and len(w) >= 4:
                        cand.append(w)
        # 3. 英文原词里的技术词（>= 4 字母，非停用词）
        for w in re.findall(r"\b[a-z][a-z_]{3,}\b", query):
            if w not in STOPWORDS_EN and w not in cand:
                cand.append(w)
        # 去重保序，取前 3
        seen, out = set(), []
        for c in cand:
            k = c.lower()
            if k not in seen:
                seen.add(k)
                out.append(c)
            if len(out) == 3:
                break
        return " ".join(out)

    def _extract_entities(self, q: str) -> list[str]:
        """技术实体：代码风格 ID、版本号、全大写缩写、函数调用、域名/路径、TitleCase 项目名。"""
        ents: list[str] = []
        for m in _TECH_ID.findall(q):
            ents.append(m)
        for m in _ACRONYM.findall(q):
            ents.append(m)
        # TitleCase 项目名：PubMed / OpenAlex / SQLite / GitHub / Rust / Exa
        # （TitleCase 且内部有大写，或其小写形式在映射表/已知技术词表里）
        from lumen.retrieve.nav import ENTITY_SITES
        known = set(ENTITY_SITES) | {"asyncio", "tokio", "rust", "docker", "kubernetes", "postgres", "postgresql",
                                     "sqlite", "redis", "mongodb", "react", "vue", "nextjs", "vite", "django",
                                     "ansible", "npm", "github", "git", "linux", "windows", "macos",
                                     "typescript", "javascript", "java", "kafka", "nginx", "exa"}
        for w in re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}\b", q):
            if w in ENTITY_SITES or w.lower() in known or (any(c.isupper() for c in w[1:]) and w.lower() not in STOPWORDS_EN):
                ents.append(w)
        # 纯小写技术词：只认已知列表，避免 registry/search 这类普通词混入
        for w in re.findall(r"\b[a-z][a-z0-9]{2,}\b", q):
            if w in known:
                ents.append(w)
        seen, out = set(), []
        for e in ents:
            k = e.lower()
            if k not in seen and k not in STOPWORDS_EN:
                seen.add(k)
                out.append(e)
        return out

    def _keywords_zh(self, q: str) -> str:
        """jieba 分词 → 去停用词 → 保留技术词和有意义中文词。"""
        out: list[str] = []
        for tok in jieba.cut(q):
            tok = tok.strip()
            if not tok or tok in ("，", "。", "？", "！", "、", "：", "；"):
                continue
            if _has_cjk(tok):
                if tok in STOPWORDS_ZH or len(tok) < 2 and tok not in ("锁",):
                    continue
                out.append(tok)
            else:
                # 英文/数字 token：去停用词
                for w in re.findall(r"[A-Za-z0-9_.\-:()]+", tok):
                    if w.lower() not in STOPWORDS_EN:
                        out.append(w)
        return " ".join(out)

    def _to_english(self, q: str, entities: list[str]) -> str:
        """中文术语→英文 + 英文实体 + 英文单词，产出一个英文关键词串。"""
        out: list[str] = []
        seen: set[str] = set()

        def push(w: str) -> None:
            k = w.lower()
            if k and k not in seen and k not in STOPWORDS_EN:
                seen.add(k)
                out.append(w)

        for zh in sorted(ZH_EN_TERMS, key=len, reverse=True):
            if zh in q:
                for w in ZH_EN_TERMS[zh].split():
                    push(w)
        for e in entities:
            if not _has_cjk(e):
                push(e)
        for w in re.findall(r"\b[A-Za-z][A-Za-z0-9_\-]*\b", q):
            push(w)
        return " ".join(out)

    def _keywords_en(self, q: str) -> str:
        words = re.findall(r"\b[A-Za-z0-9_.\-:()]+\b", q)
        return " ".join(w for w in words if w.lower() not in STOPWORDS_EN)
