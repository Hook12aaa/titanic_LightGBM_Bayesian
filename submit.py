"""Entry point that wires the full pipeline: data -> features -> model -> submission.

Loads the data, engineers features, trains the model, evaluates via
cross-validation, generates predictions, and writes a submission CSV.
"""

import pandas as pd

from data import load_train, load_test, combine, split
from features import engineer_features
from model import train_model, evaluate_model, predict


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
