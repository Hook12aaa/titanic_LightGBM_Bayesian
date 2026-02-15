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
        n_iter=30,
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
