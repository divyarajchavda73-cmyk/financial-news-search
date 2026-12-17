"""Turn text into clean words, and find synonyms."""
import re

from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer

_stemmer = PorterStemmer()
_stop_words = None


def clean_words(text):
    """'Apple Shares Are Rising!' -> ['appl', 'share', 'rise']"""
    global _stop_words
    if _stop_words is None:
        _stop_words = set(stopwords.words("english"))
    words = re.sub(r"[^a-z\s]", " ", text.lower()).split()
    return [_stemmer.stem(w) for w in words if w not in _stop_words and len(w) > 2]


def add_synonyms(words, per_word=2):
    """Add up to two WordNet synonyms for each word.

    A list is used, not a set, because the word order matters: the index also
    stores word pairs. With a set the order, and so the score, changed every run.
    """
    expanded = list(dict.fromkeys(words))
    for word in list(expanded):
        added = 0
        for meaning in wordnet.synsets(word)[:2]:
            for lemma in meaning.lemmas():
                synonym = _stemmer.stem(lemma.name().lower().split("_")[0])
                if added < per_word and synonym.isalpha() and len(synonym) > 2 and synonym not in expanded:
                    expanded.append(synonym)
                    added += 1
    return expanded
