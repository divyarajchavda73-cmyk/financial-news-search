# What changed since the class version

The class version is kept in `notebooks/original_class_project.ipynb`. It was finished in June 2026. In December 2026 the project was revisited to fix bugs, add tests and reorganize the code.

## Problems found and fixed

**1. 96% of the news was being deleted.**
The file has two date formats. The old code learned the first one and silently threw away every row in the other: 1,351,341 of 1,407,328. The 30,000 sampled headlines came from only 54,292 rows, with at most 10 per test company. Fixed in `data.py`.

**2. Scores changed between runs.**
The synonym step kept words in a Python set, which has no fixed order. The index also stores word pairs, so a new order gave a new score. Three runs gave Precision@10 of 0.082, 0.088 and 0.094. Fixed in `text.py` by keeping the order.

**3. Sentiment was worse than guessing.**
The word list was right 51% of the time. Always guessing "neutral" is right 54% of the time. A small model trained on the labeled sentences gets 72% on sentences it has not seen.

**4. Eight of the 20 test companies had little or no news.**
Microsoft, Goldman Sachs and Nike have none in this dataset, and five others have 10 or fewer headlines. The test now uses the 12 companies that work, plus 28 new queries written before looking at any results.

**5. The price direction filter was ignored** by two of the four search methods.

**6. The inverted index was built but never used.** Keyword search now uses it to find which headlines to score.

**7. Price words next to punctuation were missed,** such as "rally,".

## How much each step changed the score

Best Precision@10 among the methods:

| Version | Queries scored | Best Precision@10 |
|---|---|---|
| Class version | 17 | 0.094 |
| Class version with only the date fix | 13 | 0.308 |
| This version, the 12 original queries that work | 12 | 0.433 |
| This version, all 40 queries | 40 | 0.615 |

The rows use different queries, so they are not a strict comparison. The 28 new queries are easier, because those companies have more news. The date fix is the biggest real improvement.
