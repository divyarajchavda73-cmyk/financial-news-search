# Financial news search

![Financial News Search](images/cover.png)

Search 30,000 financial headlines by meaning, not only by exact words. A search for "firms warn about weak profits" also finds "Sina Posts Upbeat Q3 Profit, Issues Weak Q4 Forecast".

**Result:** about 6 of the top 10 results are relevant, against 5 of 10 for keyword search, on 40 test queries.

![The search page](images/search_page.png)

## The problem

Financial news describes the same event in many ways: "losing money", "posting losses", "misses estimates". Keyword search only finds the words you type, so it misses good results.

## The solution

1. **Clean** the headlines and cut words to their root.
2. **Keyword score:** an inverted index finds headlines that share a word with the query, and TF-IDF scores them.
3. **Meaning score:** Sentence-BERT turns each headline into numbers, so similar meanings score close together.
4. **Mix** the two scores half and half, and rank.
5. **Label** each result with sentiment and price direction, for filtering and for an overall mood line.

Two ways to widen the query were also tested: adding synonyms, and adding common words from the first results (feedback).

## Results

40 test queries on 30,000 headlines. A result counts as relevant if it is tagged with the right company.

| Method | Precision@10 | MAP | NDCG@10 |
|---|---|---|---|
| Keywords only | 0.540 | 0.383 | 0.554 |
| **Keywords + meaning** | **0.615** | **0.500** | **0.637** |
| Keywords + meaning + synonyms | 0.598 | 0.471 | 0.618 |
| Keywords + meaning + feedback | 0.602 | 0.461 | 0.621 |

- Adding meaning raised Precision@10 by 0.075 over keywords. The 95% range is 0.023 to 0.132, so the gain is unlikely to be luck.
- Widening the query did not help further.
- The result holds with 100,000 headlines: Precision@10 is 0.615 again, against 0.545 for keywords.
- Giving meaning more weight than half scored a little higher. The weight was left at half, because tuning it on the test queries would make the score look better than it is.
- **Sentiment:** a small trained model is right 72% of the time on sentences it has not seen. The word list it replaced was right 51%, and always guessing "neutral" gets 54%.

![Precision by method](images/search_scores.png)

## What we learned

The class version scored only 0.094. The cause was not the search method. The date reader had silently deleted 96% of the news, because the file mixes two date formats. Fixing that one line raised the best score to 0.308 with the same code. All fixes are listed in [what changed](docs/what_changed.md).

## Limits

- **The scoring is strict.** "Apple iPhone earnings" finds iPhone news, but those headlines are tagged with Apple's suppliers, so it scores zero.
- **28 of the 40 queries are new and easier.** On the 12 that come from the class project, Precision@10 is 0.433.
- **Sentiment was tested on finance sentences, not on these headlines.** It makes visible mistakes on short ones.
- **Price direction only counts words** like "rise" and "fall", so it can be fooled by a name like "Dahlman Rose".

## Run it

```
pip install -r requirements.txt
python setup_nltk.py
python build_index.py
python app.py
```

Before `build_index.py`, download the two data files listed in [data/README.md](data/README.md). Building takes a few minutes. Then open http://127.0.0.1:7860.

To repeat the scores, run `python evaluate.py` and `python evaluate_sentiment.py`. To run the tests, run `python -m pytest`.

## Files

| File | What it does |
|---|---|
| `financial_search/` | The search engine: loading, text cleaning, index, ranking, sentiment, scores |
| `build_index.py` | Builds the search index |
| `evaluate.py`, `evaluate_sentiment.py` | Measure search and sentiment quality |
| `app.py` | The search page |
| `notebooks/walkthrough.ipynb` | A short tour of each step, with output |
| `notebooks/original_class_project.ipynb` | The class version, kept for comparison |
| `docs/` | [Proposal check](docs/proposal_check.md) and [what changed](docs/what_changed.md) |
| `results/` | Scores as CSV files |
| `tests/` | Automatic checks |

## Who built what

Class project for CSC 575 Intelligent Information Retrieval, DePaul University, Spring 2026.

| Person | Part |
|---|---|
| **Divyarajsinh Chavda** | Data loading and cleaning, inverted index, TF-IDF keyword search, ranking formula, feedback method, saving and loading the index |
| Nikita Gohil | Sentiment, price direction, and the scoring of all methods |
| Ava Roelle | Sentence-BERT embeddings, synonyms, and the web app |

The original system was designed and built by the team in Spring 2026 (see `notebooks/original_class_project.ipynb`). In December 2026 the project was revisited to fix bugs, add tests and reorganize the code.
