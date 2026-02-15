import os
import pytest
import pandas as pd
from data import load_train, load_test, combine, split
from features import engineer_features
from submit import create_submission


EXPECTED_FEATURE_COLUMNS = [
    "Pclass", "Age", "Fare", "FamilySize",
    "Sex_encoded", "Embarked_C", "Embarked_Q", "Embarked_S",
    "Title", "CabinDeck", "FarePerPerson",
]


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

    def test_passenger_ids_preserved(self):
        assert "PassengerId" in self.engineered.columns
        assert self.engineered["PassengerId"].is_unique


class TestTitleFeature:
    """Tests for the Title feature extracted from the Name column."""

    def setup_method(self):
        """Load and combine data for each test."""
        train = load_train()
        test = load_test()
        self.combined = combine(train, test)
        self.engineered = engineer_features(self.combined)

    def test_title_column_exists(self):
        assert "Title" in self.engineered.columns

    def test_title_no_nulls(self):
        assert self.engineered["Title"].isnull().sum() == 0

    def test_title_values_are_integers(self):
        assert self.engineered["Title"].dtype in [int, "int64", "int32"]

    def test_title_value_range(self):
        assert self.engineered["Title"].min() >= 0
        assert self.engineered["Title"].max() <= 4

    def test_title_has_all_buckets(self):
        assert set(self.engineered["Title"].unique()) == {0, 1, 2, 3, 4}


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
