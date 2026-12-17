"""Step 2. Score every search method on the test queries."""
import argparse

import numpy as np
import pandas as pd

from financial_search import metrics
from financial_search.engine import METHODS, SearchEngine

NAMES = {
    "keyword": "Keywords only",
    "hybrid": "Keywords + meaning",
    "synonyms": "Keywords + meaning + synonyms",
    "feedback": "Keywords + meaning + feedback",
}


def score_queries(engine, queries, method, alpha=0.5):
    """One row of scores per query. A headline is relevant if it has the right ticker."""
    tags = engine.news["stocks"].str.split().map(set)
    rows = []
    for query, tickers in zip(queries["query"], queries["tickers"]):
        relevant = tags.map(lambda t: bool(t & set(tickers.split())))
        total = int(relevant.sum())
        if total == 0:
            continue
        results = engine.search(query, method=method, top_k=20, alpha=alpha)
        hits = relevant.loc[results.index].tolist()
        rows.append({
            "query": query,
            "relevant_in_index": total,
            "Precision@10": metrics.precision(hits),
            "Recall@10": metrics.recall(hits, total),
            "F1@10": metrics.f1(hits, total),
            "Found any@10": metrics.found_any(hits),
            "MAP": metrics.average_precision(hits, total),
            "NDCG@10": metrics.ndcg(hits, total),
        })
    return pd.DataFrame(rows)


def difference(a, b, seed=0):
    """Average gain of b over a, with a 95% range from resampling the queries."""
    gap = (b - a).to_numpy()
    samples = np.random.default_rng(seed).choice(gap, (10_000, len(gap))).mean(axis=1)
    return gap.mean(), *np.percentile(samples, [2.5, 97.5])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default="data/index.pkl")
    parser.add_argument("--queries", default="data/test_queries.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    engine = SearchEngine.load(args.index)
    queries = pd.read_csv(args.queries)
    scores = {m: score_queries(engine, queries, m) for m in METHODS}

    table = pd.DataFrame({NAMES[m]: s.drop(columns=["query", "relevant_in_index"]).mean() for m, s in scores.items()}).T
    table.index.name = "Method"
    print(f"{len(engine.news):,} headlines, {len(scores['keyword'])} of {len(queries)} queries scored\n")
    print(table.round(3).to_string())

    print("\nGain in Precision@10 over keywords only (95% range):")
    for m in METHODS[1:]:
        gain, low, high = difference(scores["keyword"]["Precision@10"], scores[m]["Precision@10"])
        print(f"  {NAMES[m]:<32} {gain:+.3f}  ({low:+.3f} to {high:+.3f})")

    print("\nKeywords + meaning, by where the query came from:")
    for source, group in queries.groupby("source"):
        part = scores["hybrid"][scores["hybrid"]["query"].isin(group["query"])]
        print(f"  {source:<8} {len(part)} queries: Precision@10 {part['Precision@10'].mean():.3f}")

    print("\nBalance between keywords and meaning (Keywords + meaning method):")
    sweep = {a: score_queries(engine, queries, "hybrid", a)["NDCG@10"].mean() for a in (0, 0.25, 0.5, 0.75, 1)}
    print("  " + "  ".join(f"alpha {a}: {v:.3f}" for a, v in sweep.items()))

    table.round(4).to_csv(f"{args.out}/search_scores.csv")
    pd.concat([s.assign(method=NAMES[m]) for m, s in scores.items()]).round(4).to_csv(
        f"{args.out}/search_scores_per_query.csv", index=False)
