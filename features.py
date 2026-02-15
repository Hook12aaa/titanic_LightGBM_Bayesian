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
    - Title: extracted from Name column, bucketed (Mr=0, Mrs=1, Miss=2, Master=3, Rare=4)
    - CabinDeck: first character of Cabin (A=0..G=6, T=7), missing = -1
    - FarePerPerson: Fare divided by number of passengers sharing the same Ticket, missing = -1
    - Embarked: fill missing with 'Missing', one-hot encode into Embarked_C, Embarked_Q, Embarked_S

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

    title = df["Name"].str.split(",").str[1].str.split(".").str[0].str.strip()
    title_mapping = {
        "Mr": 0, "Mrs": 1, "Mme": 1,
        "Miss": 2, "Mlle": 2, "Ms": 2,
        "Master": 3,
    }
    df["Title"] = title.map(title_mapping).fillna(4).astype(int)

    cabin_deck = df["Cabin"].str[0]
    deck_mapping = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6, "T": 7}
    df["CabinDeck"] = cabin_deck.map(deck_mapping).fillna(-1).astype(int)

    ticket_counts = df.groupby("Ticket")["Ticket"].transform("count")
    df["FarePerPerson"] = df["Fare"] / ticket_counts
    df["FarePerPerson"] = df["FarePerPerson"].fillna(-1)

    df["Sex_encoded"] = df["Sex"].map({"female": 1, "male": 0})
    df["Age"] = df["Age"].fillna(-1)
    df["Fare"] = df["Fare"].fillna(-1)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

    df["Embarked"] = df["Embarked"].fillna("Missing")
    embarked_dummies = pd.get_dummies(df["Embarked"], prefix="Embarked")
    for col in ["Embarked_C", "Embarked_Q", "Embarked_S"]:
        df[col] = embarked_dummies[col].astype(int) if col in embarked_dummies.columns else 0

    columns_to_drop = ["Name", "Ticket", "Cabin", "SibSp", "Parch", "Sex", "Embarked"]
    df = df.drop(columns=columns_to_drop)

    return df
