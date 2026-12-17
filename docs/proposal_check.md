# What we promised and what was built

The team's project proposal set four goals. This page checks each one.

**Problem:** financial news uses many words for the same thing. A search for "companies losing money" misses a headline that says "firms posting losses", because the words don't match.

| Goal in the proposal | Status | Where |
|---|---|---|
| Find relevant financial news for a query | Done | `financial_search/engine.py` |
| Combine keyword search with search by meaning | Done | `SearchEngine.score` |
| Show sentiment and price direction | Done. The overall mood of the results was added in this version. | `financial_search/signals.py` |
| Measure quality with standard search metrics | Done. Recall, F1 and top-10 success were promised but missing, and were added in this version. | `financial_search/metrics.py`, `evaluate.py` |
| A simple page to search and filter | Done. Filters now work with every method. | `app.py` |

**Not built**

- Commodity price data, such as gas prices. The system only uses news headlines.
- Filtering by topic or date, which the proposal listed as optional.

**Changed on purpose**

The proposal said headlines with strong sentiment should rank higher. Testing showed this hurts: Precision@10 drops from 0.615 to 0.572, because an emotional headline is not a more relevant one. Sentiment is now a label and a filter, not part of the score.
