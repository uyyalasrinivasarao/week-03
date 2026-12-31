"""Runs the test cases for both algorithms and prints the observed results."""
import numpy as np
from sklearn.linear_model import LinearRegression

import classification
import regression


def check(rows, case, inp, expected, func):
    try:
        actual, ok = func()
    except Exception as e:
        actual, ok = f"{type(e).__name__}: {e}", False
    rows.append([case, inp, expected, actual, "PASS" if ok else "FAIL"])


def rejects(x):
    def f():
        try:
            regression.validate(x)
        except ValueError as e:
            return f"ValueError: {e}", True
        return "accepted", False
    return f


def predict(model, x):
    def f():
        p = model.predict(regression.validate(x))
        return f"shape={p.shape} values={p.round(2).tolist()}", p.shape == (len(x),) and bool(np.isfinite(p).all())
    return f


def run(r, c):
    rows = []
    check(rows, "T1", "one delivery [5,2,1]", "one finite number", predict(r["model"], [[5, 2, 1]]))
    check(rows, "T2", "duplicate rows", "identical predictions", lambda: (
        str((p := r["model"].predict([[5, 2, 1]] * 2)).round(2).tolist()), bool(np.isclose(p[0], p[1]))))
    check(rows, "T3", "zero values [0,0,0]", "one finite number", predict(r["model"], [[0, 0, 0]]))
    check(rows, "T4", "empty input", "ValueError", rejects(np.empty((0, 3))))
    check(rows, "T5", "negative distance", "ValueError", rejects([[-1, 2, 1]]))
    check(rows, "T6", "wine held-out rows", "one class in {0,1,2} per row", lambda: (
        f"{len(c['pred'])} predictions, classes={sorted(set(c['pred'].tolist()))}",
        len(c["pred"]) == c["test"] and set(c["pred"].tolist()) <= {0, 1, 2}))
    check(rows, "T7", "selected regressor vs dummy", "lower held-out MAE", lambda: (
        f"{r['mae']:.3f} vs {r['base_mae']:.3f}", r["mae"] < r["base_mae"]))
    check(rows, "T8", "exact line y=2x+1, x=4", "9.0", lambda: (
        f"{(v := float(LinearRegression().fit([[0],[1],[2]], [1,3,5]).predict([[4]])[0])):.6f}",
        bool(np.isclose(v, 9.0))))
    print("TESTS")
    for row in rows:
        print(" | ".join(row))


if __name__ == "__main__":
    run(regression.regression(), classification.classification())
