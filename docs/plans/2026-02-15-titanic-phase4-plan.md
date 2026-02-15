# Phase 4 — Fix Overfitting: Constrain + Regularize Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Fix the 8% CV-to-leaderboard gap (85.30% CV → 77.03% Kaggle) by constraining model complexity, adding regularization, and fixing evaluation leakage.

**Architecture:** Rewrite `model.py` only. Tighten `SEARCH_SPACES` to prevent overfit hyperparameters, add L1/L2 regularization params, replace the leaky `evaluate_model()` with honest `cross_val_score` using conservative fixed params, reduce search iterations. All other files unchanged.

**Tech Stack:** Python 3.10, lightgbm, scikit-learn, scikit-optimize

---

### Task 1: Constrain Search Space and Add Regularization

**Files:**
- Modify: `model.py:21-29`

**Step 1: Replace SEARCH_SPACES**

Replace the existing `SEARCH_SPACES` dict (lines 21-29 of `model.py`) with:

```python
SEARCH_SPACES = {
    "n_estimators": Integer(50, 200),
    "max_depth": Integer(2, 4),
    "learning_rate": Real(0.01, 0.2, prior="log-uniform"),
    "num_leaves": Integer(7, 31),
    "min_child_samples": Integer(20, 80),
    "subsample": Real(0.6, 0.9),
    "colsample_bytree": Real(0.5, 0.9),
    "reg_alpha": Real(0.0, 1.0),
    "reg_lambda": Real(0.0, 2.0),
}
```

**Step 2: Reduce n_iter in train_model**

In `train_model()`, change `n_iter=50` to `n_iter=30` (line 53 of `model.py`).

**Step 3: Verify it runs**

Run: `python3 -c "from model import SEARCH_SPACES; print(len(SEARCH_SPACES))"`
Expected: `9`

**Step 4: Commit**

```bash
git add model.py
git commit -m "feat: constrain search space, add L1/L2 regularization, reduce n_iter to 30"
```

---

### Task 2: Fix evaluate_model Leakage

**Files:**
- Modify: `model.py:67-98`

**Step 1: Rewrite evaluate_model**

Replace the entire `evaluate_model` function (lines 67-98 of `model.py`) with:

```python
def evaluate_model(train_df: pd.DataFrame) -> dict[str, float]:
    """Evaluate LightGBM using 5-fold stratified cross-validation.

    Uses conservative fixed hyperparameters to give an honest baseline
    accuracy estimate without hyperparameter leakage. This score will
    be lower than what BayesSearchCV reports, but more representative
    of true generalization performance.

    Args:
        train_df: Engineered training DataFrame with FEATURE_COLUMNS and Survived.

    Returns:
        Dictionary with 'mean_accuracy' and 'std_accuracy' keys.
    """
    X = train_df[FEATURE_COLUMNS]
    y = train_df["Survived"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    baseline = LGBMClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        num_leaves=15,
        min_child_samples=30,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        verbose=-1,
    )
    scores = cross_val_score(baseline, X, y, cv=cv, scoring="accuracy")

    return {"mean_accuracy": scores.mean(), "std_accuracy": scores.std()}
```

**Step 2: Verify evaluate_model runs**

Run: `python3 -c "from data import load_train, load_test, combine, split; from features import engineer_features; from model import evaluate_model; combined = combine(load_train(), load_test()); eng = engineer_features(combined); train, _ = split(eng); r = evaluate_model(train); print(f'{r[\"mean_accuracy\"]:.4f}')"`
Expected: Prints a CV accuracy value (probably around 82-83%) — this is the honest baseline score.

**Step 3: Commit**

```bash
git add model.py
git commit -m "fix: replace leaky evaluate_model with honest fixed-param cross-validation"
```

---

### Task 3: Run Full Pipeline and Submit

**Step 1: Run the full pipeline**

Run: `python3 submit.py`
Expected: Prints honest baseline CV accuracy (~82-83%), then BayesSearchCV best params and best CV accuracy, then writes submission.csv.

**Step 2: Run all tests**

Run: `pytest test_data.py -v`
Expected: All 39 tests PASS

**Step 3: Submit to Kaggle**

Run: `kaggle competitions submit -c titanic -f submission.csv -m "Phase 4: constrained + regularized LightGBM"`
Expected: Successfully submitted

**Step 4: Check leaderboard score**

Run: `sleep 20 && kaggle competitions submissions -c titanic | head -5`
Expected: Shows new submission with public score (target: higher than 0.77033)

**Step 5: Commit**

```bash
git add model.py
git commit -m "chore: Phase 4 complete — constrained + regularized LightGBM"
```
