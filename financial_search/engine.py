"""The search engine: four ways to rank headlines for a query."""
import pickle
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .index import InvertedIndex
from .signals import train_sentiment, trend, word_list_sentiment
from .text import add_synonyms, clean_words

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
METHODS = ["keyword", "hybrid", "synonyms", "feedback"]


def load_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def scale(scores):
    """Stretch scores to the range 0 to 1 so two kinds of score can be mixed."""
    low, high = scores.min(), scores.max()
    return (scores - low) / (high - low + 1e-9)


class SearchEngine:
    def __init__(self, news, labeled=None, model=None):
        """news: the table from data.load_news.
        labeled: sentences with a known sentiment, used to train the sentiment model.
        model: anything with .encode(list of texts). Default is Sentence-BERT.
        """
        self.news = news.copy()
        self.words = [clean_words(h) for h in news["headline"]]
        self.news["trend"] = [trend(h) for h in news["headline"]]

        self.index = InvertedIndex(self.words)
        self.vectorizer = TfidfVectorizer(max_features=10_000, min_df=2, max_df=0.95, ngram_range=(1, 2))
        self.tfidf = self.vectorizer.fit_transform([" ".join(w) for w in self.words])

        self.model = model or load_model()
        self.meaning = self._encode(list(news["headline"]))

        if labeled is None:
            self.news["sentiment"] = [word_list_sentiment(h) for h in news["headline"]]
        else:
            classifier = train_sentiment(self._encode(list(labeled["Sentence"])), labeled["Sentiment"])
            self.news["sentiment"] = classifier.predict(self.meaning)

    def _encode(self, texts):
        vectors = np.asarray(self.model.encode(texts, batch_size=64, convert_to_numpy=True), dtype=np.float32)
        return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)

    # --- scores -----------------------------------------------------------
    def keyword_scores(self, words):
        """TF-IDF similarity. Only headlines found in the inverted index are scored."""
        scores = np.zeros(len(self.news))
        rows = self.index.lookup(words)
        if rows:
            query = self.vectorizer.transform([" ".join(words)])
            scores[rows] = (self.tfidf[rows] @ query.T).toarray().ravel()
        return scores

    def meaning_scores(self, query):
        """Sentence-BERT similarity: close in meaning, even with no shared words."""
        return self.meaning @ self._encode([query])[0]

    def _mix(self, words, meaning, alpha):
        return alpha * scale(self.keyword_scores(words)) + (1 - alpha) * scale(meaning)

    def score(self, query, method="hybrid", alpha=0.5):
        """One score per headline. alpha=1 is only keywords, alpha=0 is only meaning."""
        words = clean_words(query)
        if method == "keyword":
            return self.keyword_scores(words)

        meaning = self.meaning_scores(query)
        if method == "hybrid":
            return self._mix(words, meaning, alpha)
        if method == "synonyms":
            return self._mix(add_synonyms(words), meaning, alpha)
        if method == "feedback":
            # Search once, take the 10 most common new words from the first
            # 10 results, add them to the query, and search again.
            first = np.argsort(-self._mix(words, meaning, alpha), kind="stable")[:10]
            counts = Counter(w for i in first for w in self.words[i] if w not in words)
            extra = [w for w, _ in counts.most_common(10)]
            return self._mix(words + extra, meaning, alpha)
        raise ValueError(f"method must be one of {METHODS}")

    # --- search -----------------------------------------------------------
    def search(self, query, method="hybrid", top_k=10, alpha=0.5, trend=None, sentiment=None):
        """Best headlines for a query, as a table. Filters run before ranking."""
        keep = np.ones(len(self.news), dtype=bool)
        if trend:
            keep &= (self.news["trend"] == trend).to_numpy()
        if sentiment:
            keep &= (self.news["sentiment"] == sentiment).to_numpy()
        if not clean_words(query):
            keep[:] = False

        scores = np.where(keep, self.score(query, method, alpha), -1.0) if keep.any() else np.full(len(keep), -1.0)
        best = np.argsort(-scores, kind="stable")[:top_k]
        best = best[scores[best] > 0]
        results = self.news.iloc[best].copy()
        results["score"] = scores[best].round(4)
        return results

    # --- save and load ------------------------------------------------------
    def save(self, path):
        state = {k: v for k, v in self.__dict__.items() if k != "model"}
        with open(path, "wb") as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, path, model=None):
        """Only load index files you made yourself: pickle files can run code."""
        engine = cls.__new__(cls)
        with open(path, "rb") as f:
            engine.__dict__.update(pickle.load(f))
        engine.model = model or load_model()
        return engine
