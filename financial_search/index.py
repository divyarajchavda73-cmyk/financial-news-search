"""Inverted index: for every word, the list of headlines that contain it."""
from collections import Counter, defaultdict


class InvertedIndex:
    def __init__(self, documents):
        """documents: a list of word lists, one per headline."""
        self.postings = defaultdict(list)
        for doc_id, words in enumerate(documents):
            for word, count in Counter(words).items():
                self.postings[word].append((doc_id, count))

    def lookup(self, words):
        """Ids of the headlines that contain at least one of the words."""
        found = set()
        for word in words:
            found.update(doc_id for doc_id, _ in self.postings.get(word, []))
        return sorted(found)
