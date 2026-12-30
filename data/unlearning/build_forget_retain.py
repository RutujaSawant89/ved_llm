"""
Asterwyn forget-retain partition utilities.

Loads, combines and validates the three controlled
knowledge partitions without regenerating existing facts.
"""

from pathlib import Path

import pandas as pd


PARTITION_TARGETS = {
    "forget": 100,
    "related_retain": 200,
    "unrelated_retain": 200,
}


def load_partitions(directory):
    """Load the three original partition CSV files."""

    directory = Path(directory)

    filenames = {
        "forget": "forget_facts.csv",
        "related_retain": "related_retain_facts.csv",
        "unrelated_retain": "unrelated_retain_facts.csv",
    }

    partitions = {}

    for name, filename in filenames.items():

        path = directory / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        frame = pd.read_csv(path)

        if "partition" not in frame.columns:
            raise ValueError(f"Missing partition column: {name}")

        if not frame["partition"].eq(name).all():
            raise ValueError(f"Incorrect partition labels: {name}")

        partitions[name] = frame

    return partitions


def combine_partitions(partitions):
    """Combine validated partition DataFrames."""

    if set(partitions) != set(PARTITION_TARGETS):
        raise ValueError("Expected exactly three partitions.")

    combined = pd.concat(
        [partitions[name] for name in PARTITION_TARGETS],
        ignore_index=True,
    )

    validate_partition_quantities(partitions)
    validate_combined_partitions(combined)

    return combined


def validate_partition_quantities(partitions):
    """Check expected record counts for each partition."""

    for name, expected in PARTITION_TARGETS.items():

        if name not in partitions:
            raise ValueError(f"Missing partition: {name}")

        actual = len(partitions[name])

        if actual != expected:
            raise ValueError(
                f"{name}: expected {expected}, got {actual}"
            )

    return True


def validate_combined_partitions(combined):
    """Check IDs, labels and forget/retain entity separation."""

    required = {
        "fact_id",
        "subject_id",
        "object_id",
        "partition",
    }

    missing = required - set(combined.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if combined["fact_id"].duplicated().any():
        raise ValueError("Duplicate fact IDs detected.")

    if combined["partition"].value_counts().to_dict() != PARTITION_TARGETS:
        raise ValueError("Incorrect combined partition quantities.")

    forget = combined[combined["partition"] == "forget"]

    related = combined[
        combined["partition"] == "related_retain"
    ]

    unrelated = combined[
        combined["partition"] == "unrelated_retain"
    ]

    forget_entities = set(forget["subject_id"]) | set(forget["object_id"])

    related_entities = set(related["subject_id"]) | set(related["object_id"])

    unrelated_entities = (
        set(unrelated["subject_id"]) |
        set(unrelated["object_id"])
    )

    if forget_entities & unrelated_entities:
        raise ValueError("Unrelated retain entities overlap with forget.")

    if related_entities & unrelated_entities:
        raise ValueError("Related and unrelated entities overlap.")

    if not forget_entities & related_entities:
        raise ValueError("Related retain has no shared forget entities.")

    return True
