"""Fast checks on a tiny made-up news set. Run with: pytest"""
import hashlib

import numpy as np
import pandas as pd
import pytest

from financial_search import metrics
from financial_search.data import clean_news, parse_dates
from financial_search.engine import METHODS, SearchEngine
from financial_search.index import InvertedIndex
from financial_search.signals import summarize, trend
from financial_search.text import add_synonyms, clean_words


class FakeModel:
    """Stands in for Sentence-BERT so the tests need no download."""

    def encode(self, texts, **_):
        rows = []
        for text in texts:
            row = np.zeros(64)
            for word in clean_words(text):
                row[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1
            rows.append(row)
        return np.array(rows)


RAW = pd.DataFrame({
    "headline": ["Apple shares rise on iPhone sales", "Apple shares rise on iPhone sales",
                 "Oil prices fall as demand drops", "Oil prices rally, Exxon gains",
                 "Tesla opens new factory", "Tesla shares fall after recall",
                 "Apple opens new store"],
    "publisher": "x",
    "date": ["2020-06-05 10:30:54-04:00", "2020-06-05 10:30:54-04:00", "2020-05-22 00:00:00",
             "2020-05-21 00:00:00", "2019-01-02 00:00:00", "2019-01-03 00:00:00", "2018-01-03 00:00:00"],
    "stock": ["AAPL", "QQQ", "XOM", "XOM", "TSLA", "TSLA", "AAPL"],
})


@pytest.fixture(scope="module")
def engine():
    return SearchEngine(clean_news(RAW), model=FakeModel())


def test_both_date_formats_are_kept():
    assert parse_dates(RAW["date"]).notna().all()


def test_repeated_headline_becomes_one_row_with_all_tickers():
    news = clean_news(RAW)
    assert len(news) == 6
    assert news.set_index("headline").loc["Apple shares rise on iPhone sales", "stocks"] == "AAPL QQQ"


def test_synonym_order_never_changes():
    words = clean_words("stock prices going up")
    expanded = add_synonyms(words)
    assert expanded[: len(words)] == words
    assert len(expanded) == len(set(expanded))


def test_inverted_index_finds_the_right_headlines():
    index = InvertedIndex([["oil", "price"], ["appl"], ["oil", "oil"]])
    assert index.lookup(["oil"]) == [0, 2]
    assert index.postings["oil"] == [(0, 1), (2, 2)]
    assert index.lookup(["missing"]) == []


def test_index_lookup_gives_the_same_scores_as_scoring_everything(engine):
    words = clean_words("apple shares rise")
    everything = (engine.tfidf @ engine.vectorizer.transform([" ".join(words)]).T).toarray().ravel()
    assert np.allclose(engine.keyword_scores(words), everything)


@pytest.mark.parametrize("method", METHODS)
def test_filter_works_with_every_method(engine, method):
    results = engine.search("oil prices", method=method, trend="decrease")
    assert len(results) and (results["trend"] == "decrease").all()


@pytest.mark.parametrize("method", METHODS)
def test_best_result_is_on_topic(engine, method):
    assert "Oil" in engine.search("oil prices", method=method).iloc[0]["headline"]


def test_empty_query_returns_nothing(engine):
    assert engine.search("  ").empty
    assert summarize(engine.search("")) == "No results."


def test_trend_ignores_punctuation():
    assert trend("Stocks rally, oil gains!") == "increase"


def test_metrics_by_hand():
    hits = [True, False, True] + [False] * 7
    assert metrics.precision(hits) == 0.2
    assert metrics.recall(hits, total=4) == 0.5
    assert metrics.average_precision(hits, total=2) == pytest.approx((1 + 2 / 3) / 2)
    assert metrics.ndcg([True] * 10, total=10) == pytest.approx(1.0)


def test_save_and_load(engine, tmp_path):
    engine.save(tmp_path / "index.pkl")
    again = SearchEngine.load(tmp_path / "index.pkl", model=FakeModel())
    assert again.search("apple store")["headline"].tolist() == engine.search("apple store")["headline"].tolist()
