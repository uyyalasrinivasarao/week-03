"""Algorithm 2: classification - predict the wine cultivar class."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
OUT = Path(__file__).parent / "outputs"


def classification(ks=(3, 5, 9)):
    data = load_wine()
    X_dev, X_test, y_dev, y_test = train_test_split(
        data.data, data.target, test_size=0.25, stratify=data.target, random_state=SEED)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_dev, y_dev))
    models = {"dummy_majority": DummyClassifier(),
              "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
              "svm_rbf": make_pipeline(StandardScaler(), SVC())}
    for k in ks:
        models[f"knn_k{k}"] = make_pipeline(StandardScaler(), KNeighborsClassifier(k))
    cv = {name: cross_val_score(m, X_dev, y_dev, cv=folds).mean() for name, m in models.items()}
    best = max(cv, key=cv.get)  # ties go to the model listed first
    pred = models[best].fit(X_dev, y_dev).predict(X_test)
    errors = [(int(i), int(y_test[i]), int(pred[i])) for i in np.flatnonzero(pred != y_test)]
    return dict(dev=len(y_dev), test=len(y_test), cv=cv, best=best, pred=pred,
                acc=accuracy_score(y_test, pred), f1=f1_score(y_test, pred, average="macro"),
                cm=confusion_matrix(y_test, pred).tolist(), errors=errors)


def report(c):
    lines = ["CLASSIFICATION (target: wine cultivar class 0/1/2)",
              f"split: development={c['dev']} held_out={c['test']}", "5-fold CV accuracy (higher is better):"]
    lines += [f"  {n:16s} {v:.3f}" for n, v in c["cv"].items()]
    lines += [f"selected: {c['best']}",
              f"held-out accuracy={c['acc']:.3f} macro_F1={c['f1']:.3f}",
              f"confusion matrix (rows=actual): {c['cm']}",
              f"errors (test row, actual, predicted): {c['errors']}"]
    print("\n".join(lines))


def plot(c):
    """Save the two classification images."""
    OUT.mkdir(exist_ok=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5), num="Classification")
    bars = a.barh(list(c["cv"]), list(c["cv"].values()))
    a.bar_label(bars, fmt="%.3f", padding=3)
    a.invert_yaxis()
    a.set(title="5-fold CV accuracy (higher is better)", xlabel="Accuracy", xlim=(0, 1.15))
    ConfusionMatrixDisplay(np.array(c["cm"]), display_labels=[0, 1, 2]).plot(
        ax=b, cmap="Blues", colorbar=False)
    b.set_title(f"Held-out confusion matrix ({c['best']})")
    fig.tight_layout()
    fig.savefig(OUT / "classification.png", dpi=130)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, nargs="+", default=[3, 5, 9])
    p.add_argument("--no-show", action="store_true", help="do not open image windows")
    a = p.parse_args()
    c = classification(a.k)
    report(c)
    plot(c)
    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
