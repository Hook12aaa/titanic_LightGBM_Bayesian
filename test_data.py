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
