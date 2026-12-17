"""Label each headline with a sentiment and a price direction."""
import re

from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.linear_model import LogisticRegression

UP = set("""rise rises rising rose gain gains gaining gained surge surges surged jump jumps
jumped climb climbs climbed soar soared rally rallied upward high higher beat beats outperform
growth grew boost boom""".split())

DOWN = set("""fall falls falling fell drop drops dropping dropped decline declines declined
plunge plunged crash crashed slump slumped downward low lower miss missed underperform loss
losses weak weaker tumble tumbled""".split())

_analyzer = None


def train_sentiment(vectors, labels):
    """Learn sentiment from labeled finance sentences.

    vectors: the Sentence-BERT vector of each sentence. 'balanced' stops the
    model from ignoring negative sentences, which are only 15% of the data.
    """
    return LogisticRegression(max_iter=3000, class_weight="balanced").fit(vectors, labels)


def word_list_sentiment(text):
    """The first version: sentiment from the VADER word list. Kept for comparison."""
    global _analyzer
    if _analyzer is None:
        _analyzer = SentimentIntensityAnalyzer()
    score = _analyzer.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "positive"
    if score <= -0.05:
        return "negative"
    return "neutral"


def trend(text):
    """'increase', 'decrease' or 'neutral', by counting up and down words."""
    words = set(re.findall(r"[a-z]+", text.lower()))  # also catches "rally," and "gains!"
    up, down = len(words & UP), len(words & DOWN)
    if up > down:
        return "increase"
    if down > up:
        return "decrease"
    return "neutral"


def summarize(results):
    """The overall mood of a page of results, in one sentence."""
    if results.empty:
        return "No results."
    mood = results["sentiment"].value_counts()
    move = results["trend"].value_counts()
    return (
        f"{len(results)} headlines: {mood.get('positive', 0)} positive, "
        f"{mood.get('negative', 0)} negative, {mood.get('neutral', 0)} neutral. "
        f"Price words: {move.get('increase', 0)} up, {move.get('decrease', 0)} down."
    )
