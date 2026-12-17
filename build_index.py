"""Step 1. Read the news, build the search index, and save it."""
import argparse

import pandas as pd

from financial_search.data import load_news
from financial_search.engine import SearchEngine

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--news", default="data/news.csv")
    parser.add_argument("--labeled", default="data/sentiment.csv", help="sentences with a known sentiment")
    parser.add_argument("--size", type=int, default=30_000, help="number of headlines to use")
    parser.add_argument("--out", default="data/index.pkl")
    args = parser.parse_args()

    news = load_news(args.news, args.size)
    print(f"{len(news):,} headlines, {news.date.min():%Y-%m-%d} to {news.date.max():%Y-%m-%d}")
    labeled = pd.read_csv(args.labeled, encoding="latin-1")
    SearchEngine(news, labeled).save(args.out)
    print(f"Saved {args.out}")
