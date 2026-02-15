# Phase 4 — Fix Overfitting: Constrain + Regularize

## Problem

85.30% CV accuracy but 77.03% Kaggle leaderboard. Three causes:
1. **Evaluation leakage** — `evaluate_model()` picks hyperparams with BayesSearchCV then evaluates on the same data
2. **Over-tuned complexity** — max_depth=8, num_leaves=54, n_estimators=500 is too expressive for 891 rows
3. **Double search waste** — both `evaluate_model()` and `train_model()` run full Bayesian search independently

## Solution

Constrain the search space so BayesSearchCV can't produce overfit models. Add L1/L2 regularization. Fix evaluation to not leak.

## Changes (model.py only)

### Constrained Search Space

| Parameter | Old Range | New Range |
|-----------|-----------|-----------|
| max_depth | 3–8 | 2–4 |
| n_estimators | 50–500 | 50–200 |
| num_leaves | 15–63 | 7–31 |
| min_child_samples | 5–50 | 20–80 |
| learning_rate | 0.01–0.3 | 0.01–0.2 |
| subsample | 0.6–1.0 | 0.6–0.9 |
| colsample_bytree | 0.6–1.0 | 0.5–0.9 |

### New Regularization Parameters

- `reg_alpha`: Real(0.0, 1.0) — L1
- `reg_lambda`: Real(0.0, 2.0) — L2

### Fix Double Search

- `evaluate_model()` — replace BayesSearchCV with simple `cross_val_score` using conservative fixed params
- `train_model()` — sole place BayesSearchCV runs, n_iter reduced from 50 to 30

### Files Unchanged

- `features.py`, `data.py`, `submit.py`, `test_data.py` — no changes
