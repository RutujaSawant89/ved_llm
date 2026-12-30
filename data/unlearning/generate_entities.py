"""
Asterwyn fictional entity registry utilities.

Supports deterministic entity ID assignment,
registry loading, generation and validation.
"""

from pathlib import Path

import pandas as pd


ENTITY_CATEGORIES = {
    "character": 20,
    "location": 20,
    "artifact": 15,
    "kingdom": 10,
    "institution": 10,
}

ENTITY_COLUMNS = [
    "entity_id",
    "entity_name",
    "entity_type",
    "universe",
]


def generate_entity_registry(
    entity_names_by_type,
    universe="Asterwyn",
):
    """
    Build a registry from explicitly supplied entity names.

    Names are supplied by category. IDs are assigned
    deterministically in category order.
    """

    records = []
    entity_number = 1

    for category, expected_count in ENTITY_CATEGORIES.items():

        names = entity_names_by_type.get(category)

        if names is None:
            raise ValueError(
                f"Missing entity category: {category}"
            )

        if len(names) != expected_count:
            raise ValueError(
                f"{category}: expected {expected_count} names, "
                f"received {len(names)}"
            )

        for name in names:

            if not isinstance(name, str) or not name.strip():
                raise ValueError("Entity names must be non-empty strings.")

            records.append({
                "entity_id": f"ENT_{entity_number:04d}",
                "entity_name": name.strip(),
                "entity_type": category,
                "universe": universe,
            })

            entity_number += 1

    registry = pd.DataFrame(
        records,
        columns=ENTITY_COLUMNS
    )

    validate_entity_registry(registry)

    return registry


def load_entity_registry(csv_path):
    """Load an existing entity registry without modifying it."""

    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    registry = pd.read_csv(csv_path)

    validate_entity_registry(registry)

    return registry


def validate_entity_registry(registry):
    """Validate registry structure, uniqueness and categories."""

    missing_columns = set(ENTITY_COLUMNS) - set(registry.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    if len(registry) != sum(ENTITY_CATEGORIES.values()):
        raise ValueError("Unexpected total entity count.")

    if registry["entity_id"].duplicated().any():
        raise ValueError("Duplicate entity IDs detected.")

    if registry["entity_name"].duplicated().any():
        raise ValueError("Duplicate entity names detected.")

    if registry[ENTITY_COLUMNS].isnull().any().any():
        raise ValueError("Null values detected in registry.")

    actual_counts = registry["entity_type"].value_counts().to_dict()

    if actual_counts != ENTITY_CATEGORIES:
        raise ValueError(
            f"Entity category counts do not match: {actual_counts}"
        )

    if not registry["universe"].eq("Asterwyn").all():
        raise ValueError("Unexpected universe name.")

    return True
