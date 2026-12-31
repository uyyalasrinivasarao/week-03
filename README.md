# Week 3: Supervised prediction comparison

## Purpose and limits
A baseline comparison for two target types. Teaching work only, not a real delivery system.

## Setup and run (Python 3.12)
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python run.py                    # both algorithms, tests and images

Each algorithm also runs on its own:

    python regression.py
    python classification.py

Text results print in the terminal and the images open in windows (add `--no-show` to skip the windows). All tests should show PASS.

## Files
| File | Contents |
|---|---|
| regression.py | Algorithm 1: delivery minutes |
| classification.py | Algorithm 2: wine class |
| run_tests.py | Test cases |
| outputs/regression.png | Model comparison and actual vs predicted |
| outputs/classification.png | Model comparison and confusion matrix |

## Data provenance
- Regression: self-created synthetic sample of 60 rows (seed 42), see `make_delivery_data`.
- Classification: built-in scikit-learn wine dataset (178 rows).

## Features and targets
- Regression: distance_km, items, traffic (0-2) -> delivery minutes. The output is numeric because minutes are a continuous quantity.
- Classification: 13 chemical measurements -> cultivar class 0/1/2. The output is a category; the numbers are labels, not amounts.
- Wine is used for classification as the task requires. It does **not** predict late/on-time deliveries.

## Method
75/25 split (stratified for wine). Models are chosen by 5-fold CV on the development rows only, with identical folds for every model. Scaling is inside the pipelines, so it is fitted on training folds only.

## Results
| Regression model | CV MAE (min) |
|---|---|
| Dummy (mean) | 14.168 |
| Linear | **3.345** |
| Polynomial degree 2 | 3.972 |
| Polynomial degree 3 | 5.363 |

Selected: linear. Held-out: MAE 3.111, RMSE 3.646, R2 0.940 (dummy MAE 12.736).

| Classifier | CV accuracy |
|---|---|
| Dummy (majority) | 0.399 |
| Logistic regression | 0.977 |
| SVM (RBF) | **0.993** |
| KNN k=3 / 5 / 9 | 0.977 / 0.955 / 0.955 |

Selected: SVM. Held-out: accuracy 0.978, macro F1 0.976.

## Controlled variation
- Degree 4 raised CV MAE to 30.147, which points to overfitting: many terms, only 45 development rows.
- Degree 1 is the same model as linear (CV MAE 3.345), so a tie between them is expected.
- k=1 gave 0.978 and k=15 gave 0.970. Neither beat SVM.

## Observations and errors
- The largest regression error was at 11.72 km, 5 items, heavy traffic: actual 67.83, predicted 60.65. The data has a distance x traffic effect that plain linear regression cannot represent.
- The one wine error: an actual class 2 sample predicted as class 1.

## Limitations
- The delivery data is generated from a formula I chose, so the scores say nothing about real deliveries.
- The test sets are small (15 and 45 rows); one row changes wine accuracy by about 2 points.
- The CV differences between the best classifiers are too small to show that one is truly better.

## Reproducing the variations
    python regression.py --degrees 1 2 4
    python classification.py --k 1 15
