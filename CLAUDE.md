# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Kaggle Titanic survival prediction competition. The user drives the problem-solving; Claude acts as a scribe — implementing what the user directs.

## Data

- `train.csv` — 891 passengers with `Survived` label. Columns: PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked
- `test.csv` — 418 passengers without labels (PassengerId starts at 892)
- `gender_submission.csv` — sample submission format: PassengerId, Survived

## Submission Format

CSV with exactly two columns: `PassengerId` and `Survived` (0 or 1). Must contain 418 rows matching test.csv PassengerIds.

## Commands

- Run tests: `pytest test_data.py -v`
- Run single test: `pytest test_data.py::TestLoadTrain::test_shape -v`
- Generate submission: `python3 submit.py`

## Architecture

Modular pipeline: `data.py` -> `features.py` -> `model.py` -> `submit.py`

- `data.py`: load_train(), load_test(), combine(), split()
- `features.py`: engineer_features() — transforms combined DataFrame
- `model.py`: train_model(), evaluate_model(), predict()
- `submit.py`: create_submission() — wires full pipeline, entry point
- `test_data.py`: pytest tests for data loading, features, and submission format

## Role

Act as a scribe: implement what the user asks, do not independently add features, analysis steps, or model choices unless directed.
