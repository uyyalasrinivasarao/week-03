"""Algorithm 1: regression - predict delivery minutes (synthetic data)."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

SEED = 42
OUT = Path(__file__).parent / "outputs"


def make_delivery_data(n=60, seed=SEED):
    """Fictional deliveries. Features: distance_km, items, traffic (0-2). Target: minutes."""
    rng = np.random.default_rng(seed)
    distance = rng.uniform(0.5, 15, n)
    items = rng.integers(1, 11, n)
    traffic = rng.integers(0, 3, n)
    minutes = (10 + 2.5 * distance + 0.8 * items + 4 * traffic
               + 0.5 * distance * traffic + rng.normal(0, 3, n))
    return np.column_stack([distance, items, traffic]), minutes


def validate(X):
    """Reject delivery inputs that the model should not score."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != 3:
        raise ValueError("expected a non-empty table with 3 columns")
    if not np.isfinite(X).all() or (X < 0).any():
        raise ValueError("values must be finite and non-negative")
    return X


def regression(degrees=(2, 3)):
    X, y = make_delivery_data()
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)
    folds = list(KFold(5, shuffle=True, random_state=SEED).split(X_dev))  # same rows for all
    models = {"dummy_mean": DummyRegressor(), "linear": LinearRegression()}
    for d in degrees:
        models[f"poly_degree_{d}"] = make_pipeline(
            PolynomialFeatures(d, include_bias=False), StandardScaler(), LinearRegression())
    cv = {name: -cross_val_score(m, X_dev, y_dev, cv=folds,
                                 scoring="neg_mean_absolute_error").mean()
          for name, m in models.items()}
    best = min(cv, key=cv.get)
    model = models[best].fit(X_dev, y_dev)
    pred = model.predict(X_test)
    base = models["dummy_mean"].fit(X_dev, y_dev).predict(X_test)
    worst = int(np.argmax(np.abs(y_test - pred)))
    return dict(dev=len(y_dev), test=len(y_test), cv=cv, best=best, model=model,
                y_test=y_test, pred=pred, mae=mean_absolute_error(y_test, pred),
                rmse=root_mean_squared_error(y_test, pred), r2=r2_score(y_test, pred),
                base_mae=mean_absolute_error(y_test, base),
                worst=(X_test[worst].round(2).tolist(), float(y_test[worst]), float(pred[worst])))


def report(r):
    lines = ["REGRESSION (target: delivery minutes, synthetic)",
             f"split: development={r['dev']} held_out={r['test']}", "5-fold CV MAE (lower is better):"]
    lines += [f"  {n:16s} {v:.3f}" for n, v in r["cv"].items()]
    lines += [f"selected: {r['best']}",
              f"held-out MAE={r['mae']:.3f} RMSE={r['rmse']:.3f} R2={r['r2']:.3f}",
              f"held-out dummy MAE={r['base_mae']:.3f}",
              f"largest error [km, items, traffic]={r['worst'][0]} actual={r['worst'][1]:.2f} predicted={r['worst'][2]:.2f}"]
    print("\n".join(lines))


def plot(r):
    """Save the two regression images."""
    OUT.mkdir(exist_ok=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5), num="Regression")
    bars = a.barh(list(r["cv"]), list(r["cv"].values()))
    a.bar_label(bars, fmt="%.3f", padding=3)
    a.invert_yaxis()
    a.set(title="5-fold CV error (lower is better)", xlabel="MAE (minutes)",
          xlim=(0, max(r["cv"].values()) * 1.18))
    b.scatter(r["y_test"], r["pred"])
    lim = [min(r["y_test"].min(), r["pred"].min()), max(r["y_test"].max(), r["pred"].max())]
    b.plot(lim, lim, "--", color="gray", label="perfect prediction")
    b.set(title="Held-out: actual vs predicted", xlabel="Actual minutes", ylabel="Predicted minutes")
    b.legend()
    fig.tight_layout()
    fig.savefig(OUT / "regression.png", dpi=130)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--degrees", type=int, nargs="+", default=[2, 3])
    p.add_argument("--no-show", action="store_true", help="do not open image windows")
    a = p.parse_args()
    r = regression(a.degrees)
    report(r)
    plot(r)
    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
