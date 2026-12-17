"""Download the NLTK word lists. Run once."""
import nltk

for name in ("stopwords", "wordnet", "vader_lexicon"):
    nltk.download(name)
