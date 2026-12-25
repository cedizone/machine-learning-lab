"""Rice grain classifier: tells two rice varieties apart from grain measurements.

Compares a simple model with a flexible one, using 5-fold cross-validation.
Usage: python rice_grain_classifier.py [grain-training.csv]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://raw.githubusercontent.com/cedizone/F1_world_championship/main/grain-training.csv"


def main(path):
    data = pd.read_csv(path, encoding="utf-8-sig")
    x, y = data.drop(columns="Class"), data["Class"]
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random forest": RandomForestClassifier(300, random_state=0, n_jobs=-1),
    }
    print(f"{len(data):,} grains, most common variety {y.value_counts(normalize=True).iloc[0]:.1%}")
    results = {}
    for name, model in models.items():
        guess = cross_val_predict(model, x, y, cv=folds)
        results[name] = (accuracy_score(y, guess), guess)
        print(f"{name}: {results[name][0]:.1%} correct")
    best = max(results, key=lambda n: results[n][0])
    ConfusionMatrixDisplay.from_predictions(y, results[best][1], cmap="Blues", colorbar=False)
    plt.title(f"{best}: {results[best][0]:.1%} correct")
    plt.gcf().set_size_inches(8, 5.6)
    plt.tight_layout()
    plt.savefig("rice_grain_classifier.png", dpi=120)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else URL)
