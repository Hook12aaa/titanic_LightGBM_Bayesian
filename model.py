"""Model training and evaluation for the Titanic survival prediction.

Provides a stacked ensemble using XGBoost, LightGBM, and RandomForest
as base models with LogisticRegression as the meta-learner. Uses
out-of-fold predictions to prevent data leakage during stacking.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


FEATURE_COLUMNS = [
    "Pclass", "Age", "Fare", "FamilySize", "IsAlone",
    "Sex_encoded", "Embarked_C", "Embarked_Q", "Embarked_S",
    "Title",
]


def _get_base_models() -> list[tuple[str, object]]:
    """Return the base models for the stacking ensemble.

    Returns:
        List of (name, model) tuples for each base learner.
    """
    return [
        ("rf", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("xgb", XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            random_state=42,
            eval_metric="logloss",
            verbosity=0,
        )),
        ("lgbm", LGBMClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            random_state=42,
            verbose=-1,
        )),
    ]


def _generate_oof_predictions(
    X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold
) -> tuple[np.ndarray, list[list[object]]]:
    """Generate out-of-fold predictions for stacking.

    For each CV fold, trains all base models on the training portion and
    predicts probabilities on the held-out portion. Collects predictions
    into a matrix used to train the meta-learner.

    Args:
        X: Feature matrix for training data.
        y: Target labels for training data.
        cv: StratifiedKFold cross-validator.

    Returns:
        Tuple of (oof_predictions, fold_models) where oof_predictions is
        an (n_samples, n_base_models) array and fold_models is a list of
        lists of fitted models per fold.
    """
    base_models = _get_base_models()
    n_samples = len(X)
    n_models = len(base_models)
    oof_preds = np.zeros((n_samples, n_models))
    fold_models = []

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train = y.iloc[train_idx]
        models_this_fold = []

        for model_idx, (name, model) in enumerate(base_models):
            model.fit(X_train, y_train)
            oof_preds[val_idx, model_idx] = model.predict_proba(X_val)[:, 1]
            models_this_fold.append(model)

        fold_models.append(models_this_fold)

    return oof_preds, fold_models


def train_model(train_df: pd.DataFrame) -> dict:
    """Train a stacked ensemble on the training data.

    Uses out-of-fold predictions from 3 base models (RandomForest, XGBoost,
    LightGBM) to train a LogisticRegression meta-learner. Also trains
    final base models on the full training set for test-time predictions.

    Args:
        train_df: Engineered training DataFrame. Must contain all columns
            listed in FEATURE_COLUMNS plus a 'Survived' column.

    Returns:
        Dictionary containing 'meta_model' (fitted LogisticRegression),
        'base_models' (list of fitted base models trained on full data),
        ready for use with predict().
    """
    X = train_df[FEATURE_COLUMNS]
    y = train_df["Survived"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_preds, _ = _generate_oof_predictions(X, y, cv)

    meta_model = LogisticRegression(random_state=42, max_iter=1000)
    meta_model.fit(oof_preds, y)

    final_base_models = []
    for name, model in _get_base_models():
        model.fit(X, y)
        final_base_models.append(model)

    return {
        "meta_model": meta_model,
        "base_models": final_base_models,
    }


def evaluate_model(train_df: pd.DataFrame) -> dict[str, float]:
    """Evaluate stacked ensemble using 5-fold stratified cross-validation.

    Generates out-of-fold predictions from base models, trains a
    meta-learner on those predictions, and reports accuracy based on
    the out-of-fold meta-learner predictions.

    Args:
        train_df: Engineered training DataFrame with FEATURE_COLUMNS and Survived.

    Returns:
        Dictionary with 'mean_accuracy' and 'std_accuracy' keys.
    """
    X = train_df[FEATURE_COLUMNS]
    y = train_df["Survived"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_preds, _ = _generate_oof_predictions(X, y, cv)

    meta_model = LogisticRegression(random_state=42, max_iter=1000)
    meta_scores = cross_val_score(meta_model, oof_preds, y, cv=cv, scoring="accuracy")

    return {"mean_accuracy": meta_scores.mean(), "std_accuracy": meta_scores.std()}


def predict(model: dict, test_df: pd.DataFrame) -> np.ndarray:
    """Generate survival predictions using the stacked ensemble.

    Each base model predicts probabilities on the test set. These
    probabilities are stacked and fed to the meta-learner for final
    predictions.

    Args:
        model: Dictionary from train_model() containing 'meta_model'
            and 'base_models'.
        test_df: Engineered test DataFrame with all FEATURE_COLUMNS.

    Returns:
        NumPy array of predicted survival values (0 or 1), one per test passenger.
    """
    X = test_df[FEATURE_COLUMNS]
    base_preds = np.column_stack([
        m.predict_proba(X)[:, 1] for m in model["base_models"]
    ])
    return model["meta_model"].predict(base_preds).astype(int)
