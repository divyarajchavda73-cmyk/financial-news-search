"""Step 3. Compare the sentiment model with the word list it replaced."""
import argparse

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from financial_search.engine import load_model
from financial_search.signals import train_sentiment, word_list_sentiment

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled", default="data/sentiment.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    data = pd.read_csv(args.labeled, encoding="latin-1")
    truth = data["Sentiment"]
    vectors = load_model().encode(data["Sentence"].tolist(), batch_size=64, convert_to_numpy=True)

    # Each sentence is labeled by a model that never saw it. The file repeats
    # some sentences, so copies of one sentence always stay in the same fold.
    trained = pd.Series(index=data.index, dtype=object)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for train, test in folds.split(vectors, truth, groups=data["Sentence"]):
        trained.iloc[test] = train_sentiment(vectors[train], truth.iloc[train]).predict(vectors[test])

    guesses = {
        "Always guess neutral": pd.Series("neutral", index=data.index),
        "VADER word list (first version)": data["Sentence"].map(word_list_sentiment),
        "Trained model (this version)": trained,
    }
    table = pd.DataFrame({
        name: {"Accuracy": accuracy_score(truth, g), "Macro F1": f1_score(truth, g, average="macro")}
        for name, g in guesses.items()
    }).T
    table.index.name = "Method"
    print(table.round(3).to_string(), "\n")
    print(classification_report(truth, trained, digits=2))
    table.round(4).to_csv(f"{args.out}/sentiment_scores.csv")
