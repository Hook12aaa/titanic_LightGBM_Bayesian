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
