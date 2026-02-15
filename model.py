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
