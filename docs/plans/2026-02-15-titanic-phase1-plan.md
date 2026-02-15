# Titanic Phase 1 — Baseline Pipeline Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a complete data → features → model → submission pipeline for the Kaggle Titanic competition using RandomForest.

**Architecture:** Modular Python scripts — `data.py` loads/combines CSVs, `features.py` engineers model-ready features, `model.py` trains and evaluates, `submit.py` wires it all together. Tests validate the data pipeline at each stage.

**Tech Stack:** Python 3.10, pandas, scikit-learn, pytest

---

### Task 1: Data Loading Module — Tests

**Files:**
- Create: `test_data.py`

**Step 1: Write failing tests for data loading**

```python
import pytest
import pandas as pd
from data import load_train, load_test, combine, split


class TestLoadTrain:
    """Tests for loading the training dataset."""

    def test_returns_dataframe(self):
        result = load_train()
        assert isinstance(result, pd.DataFrame)

    def test_shape(self):
        result = load_train()
        assert result.shape == (891, 12)

    def test_has_survived_column(self):
        result = load_train()
        assert "Survived" in result.columns

    def test_has_passenger_id(self):
        result = load_train()
        assert "PassengerId" in result.columns


class TestLoadTest:
    """Tests for loading the test dataset."""

    def test_returns_dataframe(self):
        result = load_test()
        assert isinstance(result, pd.DataFrame)

    def test_shape(self):
        result = load_test()
        assert result.shape == (418, 11)

    def test_no_survived_column(self):
        result = load_test()
        assert "Survived" not in result.columns

    def test_has_passenger_id(self):
        result = load_test()
        assert "PassengerId" in result.columns


class TestCombine:
    """Tests for combining train and test DataFrames."""

    def test_combined_row_count(self):
        train = load_train()
        test = load_test()
        combined = combine(train, test)
        assert len(combined) == 1309

    def test_has_source_column(self):
        train = load_train()
        test = load_test()
        combined = combine(train, test)
        assert "Source" in combined.columns

    def test_source_values(self):
        train = load_train()
        test = load_test()
        combined = combine(train, test)
        assert set(combined["Source"].unique()) == {"train", "test"}

    def test_passenger_ids_unique(self):
        train = load_train()
        test = load_test()
        combined = combine(train, test)
        assert combined["PassengerId"].is_unique


class TestSplit:
    """Tests for splitting combined DataFrame back into train and test."""

    def test_train_row_count(self):
        train = load_train()
        test = load_test()
        combined = combine(train, test)
        train_out, test_out = split(combined)
        assert len(train_out) == 891

    def test_test_row_count(self):
        train = load_train()
        test = load_test()
        combined = combine(train, test)
        train_out, test_out = split(combined)
        assert len(test_out) == 418

    def test_source_column_removed(self):
        train = load_train()
        test = load_test()
        combined = combine(train, test)
        train_out, test_out = split(combined)
        assert "Source" not in train_out.columns
        assert "Source" not in test_out.columns
```

**Step 2: Run tests to verify they fail**

Run: `pytest test_data.py -v`
Expected: FAIL — `ImportError: cannot import name 'load_train' from 'data'`

**Step 3: Commit**

```bash
git add test_data.py
git commit -m "test: add failing tests for data loading module"
```

---

### Task 2: Data Loading Module — Implementation

**Files:**
- Rewrite: `data.py`

**Step 1: Implement data.py with all four functions**

```python
"""Data loading and combination utilities for the Titanic dataset.

Handles loading raw CSVs, combining train and test sets into a single
DataFrame for consistent feature engineering, and splitting them back
apart for modeling.
"""

import pandas as pd


def load_train(filepath: str = "train.csv") -> pd.DataFrame:
    """Load the Titanic training dataset.

    Args:
        filepath: Path to the training CSV file.

    Returns:
        DataFrame with 891 rows and 12 columns including Survived labels.
    """
    return pd.read_csv(filepath)


def load_test(filepath: str = "test.csv") -> pd.DataFrame:
    """Load the Titanic test dataset.

    Args:
        filepath: Path to the test CSV file.

    Returns:
        DataFrame with 418 rows and 11 columns (no Survived column).
    """
    return pd.read_csv(filepath)


def combine(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Combine train and test DataFrames for consistent feature engineering.

    Adds a 'Source' column to track which dataset each row originated from.
    This allows features to be engineered identically across both sets.

    Args:
        train: Training DataFrame with Survived column.
        test: Test DataFrame without Survived column.

    Returns:
        Combined DataFrame with 'Source' column ('train' or 'test').
    """
    train = train.copy()
    test = test.copy()
    train["Source"] = "train"
    test["Source"] = "test"
    return pd.concat([train, test], ignore_index=True)


def split(combined: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a combined DataFrame back into train and test sets.

    Uses the 'Source' column to separate rows, then drops the Source column
    from both resulting DataFrames.

    Args:
        combined: DataFrame with a 'Source' column indicating origin.

    Returns:
        Tuple of (train_df, test_df) with Source column removed.
    """
    train = combined[combined["Source"] == "train"].drop(columns=["Source"]).reset_index(drop=True)
    test = combined[combined["Source"] == "test"].drop(columns=["Source"]).reset_index(drop=True)
    return train, test
```

**Step 2: Run tests to verify they pass**

Run: `pytest test_data.py -v`
Expected: All 14 tests PASS

**Step 3: Commit**

```bash
git add data.py
git commit -m "feat: implement data loading module with load, combine, split"
```

---

### Task 3: Feature Engineering Module — Tests

**Files:**
- Modify: `test_data.py` (append feature tests)

**Step 1: Write failing tests for feature engineering**

Append to `test_data.py`:

```python
from features import engineer_features


EXPECTED_FEATURE_COLUMNS = [
    "Pclass", "Age", "Fare", "FamilySize", "IsAlone",
    "Sex_encoded", "Embarked_C", "Embarked_Q", "Embarked_S",
]


class TestEngineerFeatures:
    """Tests for the feature engineering pipeline."""

    def setup_method(self):
        """Load and combine data for each test."""
        train = load_train()
        test = load_test()
        self.combined = combine(train, test)
        self.engineered = engineer_features(self.combined)

    def test_no_nulls_in_features(self):
        feature_cols = [c for c in EXPECTED_FEATURE_COLUMNS if c in self.engineered.columns]
        assert self.engineered[feature_cols].isnull().sum().sum() == 0

    def test_expected_columns_present(self):
        for col in EXPECTED_FEATURE_COLUMNS:
            assert col in self.engineered.columns, f"Missing column: {col}"

    def test_raw_columns_dropped(self):
        dropped = ["Name", "Ticket", "Cabin", "SibSp", "Parch", "Sex", "Embarked"]
        for col in dropped:
            assert col not in self.engineered.columns, f"Column should be dropped: {col}"

    def test_row_count_preserved(self):
        assert len(self.engineered) == 1309

    def test_sex_encoded_values(self):
        assert set(self.engineered["Sex_encoded"].unique()) == {0, 1}

    def test_family_size_minimum(self):
        assert self.engineered["FamilySize"].min() >= 1

    def test_is_alone_values(self):
        assert set(self.engineered["IsAlone"].unique()) == {0, 1}

    def test_passenger_ids_preserved(self):
        assert "PassengerId" in self.engineered.columns
        assert self.engineered["PassengerId"].is_unique
```

**Step 2: Run tests to verify they fail**

Run: `pytest test_data.py::TestEngineerFeatures -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'features'`

**Step 3: Commit**

```bash
git add test_data.py
git commit -m "test: add failing tests for feature engineering"
```

---

### Task 4: Feature Engineering Module — Implementation

**Files:**
- Create: `features.py`

**Step 1: Implement features.py**

```python
"""Feature engineering pipeline for the Titanic dataset.

Transforms raw passenger data into model-ready features. Designed to
operate on the combined train+test DataFrame so that all transformations
are applied consistently across both datasets.
"""

import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw columns into model-ready features.

    Applies the following transformations:
    - Sex: binary encode (female=1, male=0) as Sex_encoded
    - Age: fill missing with -1 (flag value for tree-based models)
    - Fare: fill missing with -1 (flag value for tree-based models)
    - FamilySize: SibSp + Parch + 1 (travel party size including self)
    - IsAlone: 1 if FamilySize == 1, else 0
    - Embarked: fill missing with -1, one-hot encode into Embarked_C, Embarked_Q, Embarked_S

    Drops raw columns that have been transformed or are not useful as features:
    Name, Ticket, Cabin, SibSp, Parch, Sex, Embarked.

    Args:
        df: Combined DataFrame with raw passenger data. Must contain columns:
            Sex, Age, Fare, SibSp, Parch, Embarked, Name, Ticket, Cabin.

    Returns:
        DataFrame with engineered features and raw columns removed.
        Retains PassengerId, Source, Survived (where present), Pclass,
        and all newly created feature columns.
    """
    df = df.copy()

    df["Sex_encoded"] = df["Sex"].map({"female": 1, "male": 0})
    df["Age"] = df["Age"].fillna(-1)
    df["Fare"] = df["Fare"].fillna(-1)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    df["Embarked"] = df["Embarked"].fillna("Missing")
    embarked_dummies = pd.get_dummies(df["Embarked"], prefix="Embarked")
    for col in ["Embarked_C", "Embarked_Q", "Embarked_S"]:
        df[col] = embarked_dummies[col].astype(int) if col in embarked_dummies.columns else 0

    columns_to_drop = ["Name", "Ticket", "Cabin", "SibSp", "Parch", "Sex", "Embarked"]
    df = df.drop(columns=columns_to_drop)

    return df
```

**Step 2: Run tests to verify they pass**

Run: `pytest test_data.py -v`
Expected: All 22 tests PASS (14 data + 8 features)

**Step 3: Commit**

```bash
git add features.py
git commit -m "feat: implement feature engineering pipeline"
```

---

### Task 5: Model Module — Implementation

**Files:**
- Create: `model.py`

**Step 1: Implement model.py**

```python
"""Model training and evaluation for the Titanic survival prediction.

Provides functions for training a RandomForestClassifier, evaluating
with cross-validation, and generating predictions on the test set.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score


FEATURE_COLUMNS = [
    "Pclass", "Age", "Fare", "FamilySize", "IsAlone",
    "Sex_encoded", "Embarked_C", "Embarked_Q", "Embarked_S",
]


def train_model(train_df: pd.DataFrame) -> RandomForestClassifier:
    """Train a RandomForestClassifier on the training data.

    Args:
        train_df: Engineered training DataFrame. Must contain all columns
            listed in FEATURE_COLUMNS plus a 'Survived' column.

    Returns:
        Fitted RandomForestClassifier.
    """
    X = train_df[FEATURE_COLUMNS]
    y = train_df["Survived"]
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model


def evaluate_model(train_df: pd.DataFrame) -> dict[str, float]:
    """Evaluate model performance using 5-fold stratified cross-validation.

    Args:
        train_df: Engineered training DataFrame with FEATURE_COLUMNS and Survived.

    Returns:
        Dictionary with 'mean_accuracy' and 'std_accuracy' keys.
    """
    X = train_df[FEATURE_COLUMNS]
    y = train_df["Survived"]
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    return {"mean_accuracy": scores.mean(), "std_accuracy": scores.std()}


def predict(model: RandomForestClassifier, test_df: pd.DataFrame) -> np.ndarray:
    """Generate survival predictions for the test set.

    Args:
        model: Fitted RandomForestClassifier.
        test_df: Engineered test DataFrame with all FEATURE_COLUMNS.

    Returns:
        NumPy array of predicted survival values (0 or 1), one per test passenger.
    """
    X = test_df[FEATURE_COLUMNS]
    return model.predict(X).astype(int)
```

**Step 2: Smoke test by running Python import**

Run: `python3 -c "from model import train_model, evaluate_model, predict; print('model imports OK')"`
Expected: `model imports OK`

**Step 3: Commit**

```bash
git add model.py
git commit -m "feat: implement model training and evaluation module"
```

---

### Task 6: Submission Script

**Files:**
- Create: `submit.py`

**Step 1: Implement submit.py**

```python
"""Entry point that wires the full pipeline: data → features → model → submission.

Loads the data, engineers features, trains the model, evaluates via
cross-validation, generates predictions, and writes a submission CSV.
"""

import pandas as pd

from data import load_train, load_test, combine, split
from features import engineer_features
from model import train_model, evaluate_model, predict, FEATURE_COLUMNS


def create_submission(output_path: str = "submission.csv") -> str:
    """Run the full pipeline and write a Kaggle submission CSV.

    Loads train and test data, combines them for consistent feature
    engineering, splits back apart, trains a RandomForest model,
    evaluates with cross-validation, predicts on test set, and writes
    the submission file.

    Args:
        output_path: File path for the output submission CSV.

    Returns:
        Path to the written submission CSV.
    """
    train_raw = load_train()
    test_raw = load_test()

    combined = combine(train_raw, test_raw)
    engineered = engineer_features(combined)
    train_eng, test_eng = split(engineered)

    results = evaluate_model(train_eng)
    print(f"Cross-validation accuracy: {results['mean_accuracy']:.4f} (+/- {results['std_accuracy']:.4f})")

    model = train_model(train_eng)
    predictions = predict(model, test_eng)

    submission = pd.DataFrame({
        "PassengerId": test_eng["PassengerId"].astype(int),
        "Survived": predictions,
    })
    submission.to_csv(output_path, index=False)
    print(f"Submission written to {output_path} ({len(submission)} rows)")

    return output_path


if __name__ == "__main__":
    create_submission()
```

**Step 2: Run the full pipeline**

Run: `python3 submit.py`
Expected: Prints cross-validation accuracy and writes `submission.csv` with 418 rows.

**Step 3: Verify submission format**

Run: `python3 -c "import pandas as pd; df = pd.read_csv('submission.csv'); print(df.shape, list(df.columns))"`
Expected: `(418, 2) ['PassengerId', 'Survived']`

**Step 4: Commit**

```bash
git add submit.py
git commit -m "feat: implement submission pipeline entry point"
```

---

### Task 7: Submission Format Test

**Files:**
- Modify: `test_data.py` (append submission test)

**Step 1: Add integration test for submission output**

Append to `test_data.py`:

```python
import os
from submit import create_submission


class TestSubmission:
    """Tests for the full submission pipeline."""

    def test_submission_creates_file(self, tmp_path):
        output = str(tmp_path / "test_submission.csv")
        os.chdir(os.path.dirname(os.path.abspath(__file__)))
        create_submission(output_path=output)
        assert os.path.exists(output)

    def test_submission_shape(self, tmp_path):
        output = str(tmp_path / "test_submission.csv")
        os.chdir(os.path.dirname(os.path.abspath(__file__)))
        create_submission(output_path=output)
        df = pd.read_csv(output)
        assert df.shape == (418, 2)

    def test_submission_columns(self, tmp_path):
        output = str(tmp_path / "test_submission.csv")
        os.chdir(os.path.dirname(os.path.abspath(__file__)))
        create_submission(output_path=output)
        df = pd.read_csv(output)
        assert list(df.columns) == ["PassengerId", "Survived"]

    def test_submission_survived_values(self, tmp_path):
        output = str(tmp_path / "test_submission.csv")
        os.chdir(os.path.dirname(os.path.abspath(__file__)))
        create_submission(output_path=output)
        df = pd.read_csv(output)
        assert set(df["Survived"].unique()).issubset({0, 1})
```

**Step 2: Run all tests**

Run: `pytest test_data.py -v`
Expected: All 26 tests PASS

**Step 3: Commit**

```bash
git add test_data.py
git commit -m "test: add integration tests for submission pipeline"
```

---

### Task 8: Final Cleanup and .gitignore

**Files:**
- Create: `.gitignore`
- Modify: `CLAUDE.md`

**Step 1: Create .gitignore**

```
__pycache__/
*.pyc
.pytest_cache/
submission.csv
```

**Step 2: Update CLAUDE.md with commands and architecture**

Add to CLAUDE.md:

```markdown
## Commands

- Run tests: `pytest test_data.py -v`
- Run single test: `pytest test_data.py::TestLoadTrain::test_shape -v`
- Generate submission: `python3 submit.py`

## Architecture

Modular pipeline: `data.py` → `features.py` → `model.py` → `submit.py`

- `data.py`: load_train(), load_test(), combine(), split()
- `features.py`: engineer_features() — transforms combined DataFrame
- `model.py`: train_model(), evaluate_model(), predict()
- `submit.py`: create_submission() — wires full pipeline, entry point
- `test_data.py`: pytest tests for data loading, features, and submission format
```

**Step 3: Commit**

```bash
git add .gitignore CLAUDE.md
git commit -m "chore: add gitignore and update CLAUDE.md with commands and architecture"
```
