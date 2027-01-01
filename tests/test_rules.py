"""规则改写器单元测试（jieba 本地，无网络）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lumen.retrieve.rewrite.rules import RuleRewriter, classify_intent


def perspectives(rw_result):
    return {r.perspective: r.text for r in rw_result}


class TestRewrite:
    def setup_method(self):
        self.rw = RuleRewriter()

    def test_chinese_query_produces_keyword_and_cross_lingual(self):
        rs = self.rw.rewrite("我在 Python 里用 asyncio 等一个任务，超时之后想把底层的协程安全地取消掉，应该用哪个 API？")
        ps = perspectives(rs)
        assert "keyword" in ps and "cross_lingual" in ps
        # 中文停用词被去掉（旧实现保留了"我在...里用"）
        assert "我在" not in ps["keyword"]
        # 术语映射：协程/超时/取消 → 英文
        assert "coroutine" in ps["cross_lingual"]
        assert "timeout" in ps["cross_lingual"]

    def test_source_query_is_short(self):
        rs = self.rw.rewrite("为什么我的 Docker 容器里的 Node 进程收不到 SIGTERM 信号，优雅退出不生效")
        sq = next(r for r in rs if r.perspective == "source_query")
        assert len(sq.text.split()) <= 4  # 外部关键词引擎需要短查询
        assert "docker" in sq.text.lower()

    def test_english_query_gets_keyword_only(self):
        rs = self.rw.rewrite("how to cancel an asyncio task after a deadline")
        ps = perspectives(rs)
        assert "keyword" in ps
        assert "cross_lingual" not in ps  # 已是英文，无需跨语言

    def test_titlecase_entities_extracted(self):
        # 回归：Rust / PubMed / OpenAlex 这类 TitleCase 项目名曾被漏掉
        for name in ("Rust", "PubMed", "OpenAlex"):
            assert any(e.lower() == name.lower() for e in self.rw.rewrite(f"{name} 怎么用")[0].entities), name

    def test_noise_words_not_entities(self):
        rs = self.rw.rewrite("npm registry search API 返回字段 downloads dependents")
        ents = [e.lower() for e in rs[0].entities]
        assert "registry" not in ents and "search" not in ents and "downloads" not in ents
        assert "npm" in ents

    def test_deterministic(self):
        q = "sqlite wal mode checkpoint 怎么配置"
        a = self.rw.rewrite(q)
        b = self.rw.rewrite(q)
        assert [r.text for r in a] == [r.text for r in b]


class TestIntent:
    def test_tech(self):
        assert classify_intent("postgres 查询没走索引 EXPLAIN Seq Scan")[0] == "tech"

    def test_academic(self):
        assert classify_intent("评估 RAG 检索质量的基准数据集有哪些")[0] == "academic"

    def test_news(self):
        assert classify_intent("Exa 融资 2026 估值 D 轮")[0] == "news"

    def test_entity(self):
        assert classify_intent("Common Crawl 是什么 最新版本")[0] in ("entity", "news")

    def test_default_tech(self):
        assert classify_intent("随便说点什么")[0] == "tech"
