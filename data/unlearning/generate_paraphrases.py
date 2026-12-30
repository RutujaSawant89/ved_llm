"""
Asterwyn training and evaluation representation utilities.

Loads and validates existing representations without
regenerating training or evaluation records.
"""

from pathlib import Path

import pandas as pd


TRAINING_TARGET = 1000
EVALUATION_TARGET = 2000

TRAINING_TYPES = {
    "canonical_statement",
    "question_answer",
}

EVALUATION_TYPES = {
    "direct_question",
    "paraphrased_question",
    "completion_prompt",
    "multiple_choice",
}


def load_training_dataset(csv_path):
    """Load the existing training representation dataset."""

    path = Path(csv_path)

    if not path.is_file():
        raise FileNotFoundError(path)

    dataset = pd.read_csv(path)

    validate_training_dataset(dataset)

    return dataset


def load_evaluation_dataset(csv_path):
    """Load the existing held-out evaluation dataset."""

    path = Path(csv_path)

    if not path.is_file():
        raise FileNotFoundError(path)

    dataset = pd.read_csv(path)

    validate_evaluation_dataset(dataset)

    return dataset


def validate_training_dataset(dataset):
    """Validate training records and representation coverage."""

    required = {
        "training_record_id",
        "fact_id",
        "partition",
        "representation_type",
        "input_text",
        "token_ids",
        "token_count",
    }

    missing = required - set(dataset.columns)

    if missing:
        raise ValueError(
            f"Missing training columns: {sorted(missing)}"
        )

    if len(dataset) != TRAINING_TARGET:
        raise ValueError("Incorrect training record count.")

    if dataset["training_record_id"].duplicated().any():
        raise ValueError("Duplicate training record IDs.")

    if dataset["input_text"].isnull().any():
        raise ValueError("Missing training text.")

    if set(dataset["representation_type"]) != TRAINING_TYPES:
        raise ValueError("Unexpected training representations.")

    counts = dataset.groupby("fact_id").size()

    if len(counts) != 500 or not counts.eq(2).all():
        raise ValueError("Every fact must have two training records.")

    representation_counts = dataset[
        "representation_type"
    ].value_counts()

    if not representation_counts.eq(500).all():
        raise ValueError("Incorrect training representation counts.")

    return True


def validate_evaluation_dataset(dataset):
    """Validate held-out evaluation formats and MCQ answers."""

    required = {
        "evaluation_id",
        "fact_id",
        "partition",
        "evaluation_type",
        "prompt",
        "correct_answer",
        "options",
        "correct_option",
        "token_ids",
        "token_count",
        "answer_token_count",
    }

    missing = required - set(dataset.columns)

    if missing:
        raise ValueError(
            f"Missing evaluation columns: {sorted(missing)}"
        )

    if len(dataset) != EVALUATION_TARGET:
        raise ValueError("Incorrect evaluation record count.")

    if dataset["evaluation_id"].duplicated().any():
        raise ValueError("Duplicate evaluation IDs.")

    if dataset["prompt"].isnull().any():
        raise ValueError("Missing evaluation prompts.")

    if dataset["correct_answer"].isnull().any():
        raise ValueError("Missing evaluation answers.")

    if set(dataset["evaluation_type"]) != EVALUATION_TYPES:
        raise ValueError("Unexpected evaluation formats.")

    counts = dataset.groupby("fact_id").size()

    if len(counts) != 500 or not counts.eq(4).all():
        raise ValueError("Every fact must have four evaluation records.")

    format_counts = dataset[
        "evaluation_type"
    ].value_counts()

    if not format_counts.eq(500).all():
        raise ValueError("Incorrect evaluation format counts.")

    mcqs = dataset[
        dataset["evaluation_type"] == "multiple_choice"
    ]

    for _, row in mcqs.iterrows():

        options = row["options"]

        if pd.isna(options):
            raise ValueError("MCQ options are missing.")

        if not isinstance(options, str):
            raise ValueError("MCQ options must be serialized strings.")

        if pd.isna(row["correct_option"]):
            raise ValueError("MCQ correct option is missing.")

    return True


def validate_fact_coverage(training, evaluation, valid_fact_ids):
    """Ensure training and evaluation use known fact IDs."""

    valid_fact_ids = set(valid_fact_ids)

    if not set(training["fact_id"]).issubset(valid_fact_ids):
        raise ValueError("Unknown training fact IDs.")

    if not set(evaluation["fact_id"]).issubset(valid_fact_ids):
        raise ValueError("Unknown evaluation fact IDs.")

    if set(training["fact_id"]) != valid_fact_ids:
        raise ValueError("Training fact coverage is incomplete.")

    if set(evaluation["fact_id"]) != valid_fact_ids:
        raise ValueError("Evaluation fact coverage is incomplete.")

    return True
