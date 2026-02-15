# Titanic Phase 3 — LightGBM + New Features + Bayesian Tuning Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Beat 83.95% CV accuracy by adding CabinDeck and FarePerPerson features, simplifying to a single Bayesian-tuned LightGBM, and removing the stacking ensemble.

**Architecture:** Add two features to `features.py` (CabinDeck from Cabin column, FarePerPerson from Fare/Ticket), remove IsAlone. Rewrite `model.py` to use a single LightGBMClassifier with BayesSearchCV for hyperparameter optimization. Interface preserved — `submit.py` unchanged.

**Tech Stack:** Python 3.10, pandas, scikit-learn, lightgbm, scikit-optimize, pytest

---

### Task 1: Install scikit-optimize

**Step 1: Install**

Run: `pip install scikit-optimize`

**Step 2: Verify**

Run: `python3 -c "import skopt; print('OK')"`
Expected: `OK`

---

### Task 2: New Feature Tests

**Files:**
- Modify: `test_data.py`

**Step 1: Update EXPECTED_FEATURE_COLUMNS and add new feature tests**

Replace the `EXPECTED_FEATURE_COLUMNS` list with:

```python
EXPECTED_FEATURE_COLUMNS = [
    "Pclass", "Age", "Fare", "FamilySize",
    "Sex_encoded", "Embarked_C", "Embarked_Q", "Embarked_S",
    "Title", "CabinDeck", "FarePerPerson",
]
```

Remove the `test_is_alone_values` test from `TestEngineerFeatures` (IsAlone is being removed).

Add new test class after `TestTitleFeature`:

```python
class TestNewFeatures:
    """Tests for CabinDeck and FarePerPerson features."""

    def setup_method(self):
        """Load and combine data for each test."""
        train = load_train()
        test = load_test()
        self.combined = combine(train, test)
        self.engineered = engineer_features(self.combined)

    def test_cabin_deck_exists(self):
        assert "CabinDeck" in self.engineered.columns

    def test_cabin_deck_no_nulls(self):
        assert self.engineered["CabinDeck"].isnull().sum() == 0

    def test_cabin_deck_is_integer(self):
        assert self.engineered["CabinDeck"].dtype in [int, "int64", "int32"]

    def test_cabin_deck_has_missing_flag(self):
        assert -1 in self.engineered["CabinDeck"].values

    def test_fare_per_person_exists(self):
        assert "FarePerPerson" in self.engineered.columns

    def test_fare_per_person_no_nulls(self):
        assert self.engineered["FarePerPerson"].isnull().sum() == 0

    def test_fare_per_person_non_negative_or_flag(self):
        assert self.engineered["FarePerPerson"].min() >= -1

    def test_is_alone_removed(self):
        assert "IsAlone" not in self.engineered.columns
```

**Step 2: Run tests to verify they fail**

Run: `pytest test_data.py::TestNewFeatures -v`
Expected: FAIL — CabinDeck and FarePerPerson columns don't exist

**Step 3: Commit**

```bash
git add test_data.py
git commit -m "test: add failing tests for CabinDeck, FarePerPerson, IsAlone removal"
```

---

### Task 3: New Features Implementation

**Files:**
- Modify: `features.py`

**Step 1: Add CabinDeck and FarePerPerson, remove IsAlone**

In `features.py`, add the following after the Title extraction block and before the Sex_encoded line:

```python
    cabin_deck = df["Cabin"].str[0]
    deck_mapping = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6, "T": 7}
    df["CabinDeck"] = cabin_deck.map(deck_mapping).fillna(-1).astype(int)

    ticket_counts = df.groupby("Ticket")["Ticket"].transform("count")
    df["FarePerPerson"] = df["Fare"] / ticket_counts
    df["FarePerPerson"] = df["FarePerPerson"].fillna(-1)
```

Remove the `IsAlone` line:
```python
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
```

Update the docstring to include CabinDeck and FarePerPerson descriptions, and remove IsAlone.

Note: Ticket column must NOT be dropped until after FarePerPerson is computed. The existing `columns_to_drop` list already includes Ticket, so order matters — make sure the new features are computed before the drop.

**Step 2: Run tests to verify they pass**

Run: `pytest test_data.py -v`
Expected: All tests PASS

**Step 3: Commit**

```bash
git add features.py
git commit -m "feat: add CabinDeck and FarePerPerson features, remove IsAlone"
```

---

### Task 4: Simplified LightGBM Model with Bayesian Tuning

**Files:**
- Rewrite: `model.py`

**Step 1: Rewrite model.py**

```python
"""Model training and evaluation for the Titanic survival prediction.

Provides a single LightGBM classifier with Bayesian hyperparameter
optimization using scikit-optimize's BayesSearchCV.
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from skopt import BayesSearchCV
from skopt.space import Integer, Real


FEATURE_COLUMNS = [
    "Pclass", "Age", "Fare", "FamilySize",
    "Sex_encoded", "Embarked_C", "Embarked_Q", "Embarked_S",
    "Title", "CabinDeck", "FarePerPerson",
]

SEARCH_SPACES = {
    "n_estimators": Integer(50, 500),
    "max_depth": Integer(3, 8),
    "learning_rate": Real(0.01, 0.3, prior="log-uniform"),
    "num_leaves": Integer(15, 63),
    "min_child_samples": Integer(5, 50),
    "subsample": Real(0.6, 1.0),
    "colsample_bytree": Real(0.6, 1.0),
}


def train_model(train_df: pd.DataFrame) -> LGBMClassifier:
    """Train a Bayesian-optimized LightGBM classifier.

    Runs BayesSearchCV over the hyperparameter search space using
    5-fold stratified cross-validation, then returns the best model
    retrained on the full training set.

    Args:
        train_df: Engineered training DataFrame. Must contain all columns
            listed in FEATURE_COLUMNS plus a 'Survived' column.

    Returns:
        Fitted LGBMClassifier with optimized hyperparameters.
    """
    X = train_df[FEATURE_COLUMNS]
    y = train_df["Survived"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = BayesSearchCV(
        LGBMClassifier(random_state=42, verbose=-1),
        search_spaces=SEARCH_SPACES,
        n_iter=50,
        cv=cv,
        scoring="accuracy",
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X, y)

    print(f"Best params: {search.best_params_}")
    print(f"Best CV accuracy: {search.best_score_:.4f}")

    return search.best_estimator_


def evaluate_model(train_df: pd.DataFrame) -> dict[str, float]:
    """Evaluate LightGBM using 5-fold stratified cross-validation.

    Runs Bayesian optimization to find the best hyperparameters,
    then reports the best cross-validation accuracy and its standard
    deviation across folds.

    Args:
        train_df: Engineered training DataFrame with FEATURE_COLUMNS and Survived.

    Returns:
        Dictionary with 'mean_accuracy' and 'std_accuracy' keys.
    """
    X = train_df[FEATURE_COLUMNS]
    y = train_df["Survived"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = BayesSearchCV(
        LGBMClassifier(random_state=42, verbose=-1),
        search_spaces=SEARCH_SPACES,
        n_iter=50,
        cv=cv,
        scoring="accuracy",
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X, y)

    best_model = search.best_estimator_
    scores = cross_val_score(best_model, X, y, cv=cv, scoring="accuracy")

    return {"mean_accuracy": scores.mean(), "std_accuracy": scores.std()}


def predict(model: LGBMClassifier, test_df: pd.DataFrame) -> np.ndarray:
    """Generate survival predictions using the trained LightGBM model.

    Args:
        model: Fitted LGBMClassifier from train_model().
        test_df: Engineered test DataFrame with all FEATURE_COLUMNS.

    Returns:
        NumPy array of predicted survival values (0 or 1), one per test passenger.
    """
    X = test_df[FEATURE_COLUMNS]
    return model.predict(X).astype(int)
```

**Step 2: Smoke test the full pipeline**

Run: `python3 submit.py`
Expected: Prints best params, best CV accuracy, and writes submission.csv. Bayesian search takes 1-3 minutes.

**Step 3: Commit**

```bash
git add model.py
git commit -m "feat: simplify to Bayesian-tuned LightGBM, remove stacking ensemble"
```

---

### Task 5: Run Full Test Suite

**Step 1: Run all tests**

Run: `pytest test_data.py -v`
Expected: All tests PASS

**Step 2: Commit if any fixes needed**

```bash
git add test_data.py
git commit -m "test: fix tests for Phase 3 model changes"
```

---

### Task 6: Final Verification and Comparison

**Step 1: Generate final submission**

Run: `python3 submit.py`
Expected: CV accuracy > 83.95%

**Step 2: Verify submission format**

Run: `python3 -c "import pandas as pd; df = pd.read_csv('submission.csv'); print(df.shape, list(df.columns))"`
Expected: `(418, 2) ['PassengerId', 'Survived']`

**Step 3: Final commit**

```bash
git add -A
git commit -m "chore: Phase 3 complete — tuned LightGBM with CabinDeck and FarePerPerson"
```
