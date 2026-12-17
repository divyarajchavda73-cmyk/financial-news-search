"""Load and clean the news headlines."""
import pandas as pd

COLUMNS = ["headline", "publisher", "date", "stock"]


def parse_dates(dates):
    """Read the dates, which come in two formats in the same file.

    Most rows look like '2020-05-22 00:00:00' and some look like
    '2020-06-05 10:30:54-04:00'. Without format="ISO8601", pandas learns the
    format from the first row and silently turns every other format into a
    missing value. That used to delete 96% of the news.
    """
    return pd.to_datetime(dates, format="ISO8601", errors="coerce", utc=True)


def clean_news(raw):
    """One row per headline, with every stock ticker it was tagged with."""
    news = raw[COLUMNS].dropna(subset=["headline", "stock"]).copy()
    news["date"] = parse_dates(news["date"])
    news = news.dropna(subset=["date"])

    # The same headline is repeated once per ticker, so join the tickers.
    news = news.drop_duplicates(["headline", "stock"])
    return news.groupby("headline", as_index=False, sort=True).agg(
        stocks=("stock", lambda s: " ".join(sorted(s))),
        publisher=("publisher", "first"),
        date=("date", "max"),
    )


def load_news(path, size=30_000, seed=42):
    """Read the CSV, clean it, and take a random sample that is always the same."""
    news = clean_news(pd.read_csv(path, usecols=COLUMNS))
    if size and size < len(news):
        news = news.sample(n=size, random_state=seed)
    return news.reset_index(drop=True)
