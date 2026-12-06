"""Benchmark on sklearn's iris and wine datasets.  Run: python -m fuzzy_kmeans.demo"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import FuzzyKMeansClassifier


def main() -> None:
    models = {
        "FuzzyKMeans (k=2)": FuzzyKMeansClassifier(n_prototypes=2, random_state=0),
        "FuzzyKMeans (k=3)": FuzzyKMeansClassifier(n_prototypes=3, random_state=0),
        "SVC (rbf)": make_pipeline(StandardScaler(), SVC()),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=0),
    }
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)
    print("accuracy, 5-fold stratified CV repeated 3x (mean +/- std over 15 folds)")
    print(f"{'model':20s} {'iris':>14s} {'wine':>14s}")
    data = {"iris": load_iris(return_X_y=True), "wine": load_wine(return_X_y=True)}
    for name, model in models.items():
        cells = []
        for X, y in data.values():
            s = cross_val_score(model, X, y, cv=cv)
            cells.append(f"{s.mean():.3f} +/- {s.std():.3f}")
        print(f"{name:20s} {cells[0]:>14s} {cells[1]:>14s}")

    X, y = data["iris"]
    clf = FuzzyKMeansClassifier(n_prototypes=2, random_state=0).fit(X, y)
    np.set_printoptions(precision=3, suppress=True)
    print("\nFirst iris sample:")
    print("  fuzzy memberships:", clf.fuzzy_scores(X[:1])[0])
    print("  predict_proba    :", clf.predict_proba(X[:1])[0])


if __name__ == "__main__":
    main()
