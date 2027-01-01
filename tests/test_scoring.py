"""评分器单元测试（纯函数，无网络）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lumen.eval.scoring import mrr, ndcg_at_k, norm_url, recall_at_k, registered_domain, relevance

IDEAL = ["https://docs.python.org/3/library/asyncio-task.html"]
REL = {"docs.python.org/3/library/asyncio-task": 3, "docs.python.org/3/library/asyncio": 2, "pypi.org/project/asyncio": 1}


class TestRelevance:
    def test_exact_match_is_3(self):
        assert relevance("https://docs.python.org/3/library/asyncio-task.html", IDEAL, REL) == 3

    def test_prefix_match_is_3(self):
        assert relevance("https://docs.python.org/3/library/asyncio-task.html#asyncio.wait_for", IDEAL, REL) == 3

    def test_same_registered_domain_is_2(self):
        assert relevance("https://docs.python.org/3/library/asyncio.html", IDEAL, REL) == 2

    def test_graded_label_beats_domain_rule(self):
        # pypi.org 与 ideal 域名不同，但显式标注 grade 1
        assert relevance("https://pypi.org/project/asyncio/", IDEAL, REL) == 1

    def test_unrelated_is_0(self):
        assert relevance("https://baike.baidu.com/item/wo", IDEAL, REL) == 0

    def test_www_and_scheme_insensitive(self):
        assert norm_url("http://www.Docs.Python.org/3/library/asyncio-task.html") == norm_url(IDEAL[0])


class TestNdcg:
    def test_perfect_ranking_is_1(self):
        urls = ["https://docs.python.org/3/library/asyncio-task.html",
                "https://docs.python.org/3/library/asyncio.html"]
        assert ndcg_at_k(urls, IDEAL, 10, REL) == 1.0

    def test_irrelevant_ranking_is_0(self):
        urls = ["https://example.com/a", "https://example.com/b"]
        assert ndcg_at_k(urls, IDEAL, 10, REL) == 0.0

    def test_never_exceeds_1(self):
        # 全是 grade-2 结果时也不应超过 1（旧实现的 bug）
        urls = [f"https://docs.python.org/3/page{i}" for i in range(10)]
        assert ndcg_at_k(urls, IDEAL, 10, REL) <= 1.0

    def test_position_matters(self):
        good = "https://docs.python.org/3/library/asyncio-task.html"
        at_top = ndcg_at_k([good, "https://example.com/x"], IDEAL, 10, REL)
        at_bottom = ndcg_at_k(["https://example.com/x", good], IDEAL, 10, REL)
        assert at_top > at_bottom


class TestMrrRecall:
    def test_mrr_first_position(self):
        assert mrr(["https://docs.python.org/3/library/asyncio-task.html"], IDEAL, 10, REL) == 1.0

    def test_mrr_zero_when_nothing_relevant(self):
        assert mrr(["https://example.com/x"], IDEAL, 10, REL) == 0.0

    def test_recall_counts_hits(self):
        urls = ["https://docs.python.org/3/library/asyncio.html", "https://example.com/x"]
        assert recall_at_k(urls, IDEAL, 10, REL) == 1.0  # 1 hit / 1 ideal


class TestRegisteredDomain:
    def test_subdomain_collapses(self):
        assert registered_domain("docs.docker.com") == "docker.com"
        assert registered_domain("a.b.python.org") == "python.org"

    def test_two_level_unchanged(self):
        assert registered_domain("example.com") == "example.com"

    def test_co_uk(self):
        assert registered_domain("www.bbc.co.uk") == "bbc.co.uk"
