"""Search quality scores. `hits` is a list of True/False, best result first."""
import math


def precision(hits, k=10):
    """Share of the top k that is relevant."""
    return sum(hits[:k]) / k


def recall(hits, total, k=10):
    """Share of all relevant headlines that made it into the top k."""
    return sum(hits[:k]) / total


def f1(hits, total, k=10):
    """One number that balances precision and recall."""
    p, r = precision(hits, k), recall(hits, total, k)
    return 2 * p * r / (p + r) if p + r else 0.0


def found_any(hits, k=10):
    """1 if at least one relevant headline is in the top k."""
    return float(any(hits[:k]))


def average_precision(hits, total, k=20):
    """Rewards relevant headlines that appear early."""
    found, score = 0, 0.0
    for rank, hit in enumerate(hits[:k], start=1):
        if hit:
            found += 1
            score += found / rank
    return score / min(total, k)


def ndcg(hits, total, k=10):
    """Like precision, but a hit at rank 1 counts more than a hit at rank 10."""
    gain = sum(1 / math.log2(rank + 1) for rank, hit in enumerate(hits[:k], start=1) if hit)
    best = sum(1 / math.log2(rank + 1) for rank in range(1, min(total, k) + 1))
    return gain / best
