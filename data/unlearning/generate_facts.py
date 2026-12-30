"""
Asterwyn structured knowledge fact utilities.

Provides fact loading, relationship validation,
entity reference validation and duplicate detection.
"""

from pathlib import Path

import pandas as pd


FACT_COLUMNS = [
    "fact_id",
    "subject_id",
    "subject",
    "relationship",
    "object_id",
    "object",
    "statement",
]

RELATIONSHIP_SCHEMA = {
    "owns": {
        "subjects": ["character", "institution"],
        "objects": ["artifact"],
    },
    "lives_in": {
        "subjects": ["character"],
        "objects": ["location", "kingdom"],
    },
    "protects": {
        "subjects": ["character", "institution"],
        "objects": ["kingdom", "location", "artifact"],
    },
    "created": {
        "subjects": ["character", "institution"],
        "objects": ["artifact"],
    },
    "located_in": {
        "subjects": ["institution", "artifact"],
        "objects": ["location", "kingdom"],
    },
    "governed_by": {
        "subjects": ["kingdom"],
        "objects": ["character", "institution"],
    },
    "belongs_to": {
        "subjects": ["character", "artifact", "location"],
        "objects": ["institution", "kingdom"],
    },
    "visited": {
        "subjects": ["character"],
        "objects": ["location", "kingdom"],
    },
}


def load_facts(csv_path):
    """Load structured facts from an existing CSV file."""

    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    facts = pd.read_csv(csv_path)

    validate_fact_schema(facts)

    return facts


def validate_fact_schema(facts):
    """Check required columns and non-empty fact fields."""

    missing = set(FACT_COLUMNS) - set(facts.columns)

    if missing:
        raise ValueError(
            f"Missing fact columns: {sorted(missing)}"
        )

    if facts.empty:
        raise ValueError("Fact dataset is empty.")

    if facts[FACT_COLUMNS].isnull().any().any():
        raise ValueError("Null values found in fact records.")

    return True


def validate_entity_references(facts, entity_registry):
    """Check fact entity IDs and names against the registry."""

    entity_lookup = entity_registry.set_index("entity_id")

    for _, fact in facts.iterrows():

        subject_id = fact["subject_id"]
        object_id = fact["object_id"]

        if subject_id not in entity_lookup.index:
            raise ValueError(
                f"Invalid subject ID: {subject_id}"
            )

        if object_id not in entity_lookup.index:
            raise ValueError(
                f"Invalid object ID: {object_id}"
            )

        if entity_lookup.loc[subject_id, "entity_name"] != fact["subject"]:
            raise ValueError(
                f"Subject name mismatch: {fact['fact_id']}"
            )

        if entity_lookup.loc[object_id, "entity_name"] != fact["object"]:
            raise ValueError(
                f"Object name mismatch: {fact['fact_id']}"
            )

    return True


def validate_relationships(facts, entity_registry):
    """Check relationship subject/object category compatibility."""

    entity_types = entity_registry.set_index(
        "entity_id"
    )["entity_type"]

    for _, fact in facts.iterrows():

        relation = fact["relationship"]

        if relation not in RELATIONSHIP_SCHEMA:
            raise ValueError(
                f"Unknown relationship: {relation}"
            )

        rules = RELATIONSHIP_SCHEMA[relation]

        subject_type = entity_types[fact["subject_id"]]
        object_type = entity_types[fact["object_id"]]

        if subject_type not in rules["subjects"]:
            raise ValueError(
                f"Invalid subject category for {fact['fact_id']}"
            )

        if object_type not in rules["objects"]:
            raise ValueError(
                f"Invalid object category for {fact['fact_id']}"
            )

    return True


def validate_unique_facts(facts):
    """Detect duplicate IDs, triples and statements."""

    if facts["fact_id"].duplicated().any():
        raise ValueError("Duplicate fact IDs detected.")

    triples = [
        "subject_id",
        "relationship",
        "object_id",
    ]

    if facts.duplicated(subset=triples).any():
        raise ValueError("Duplicate fact triples detected.")

    if facts["statement"].duplicated().any():
        raise ValueError("Duplicate fact statements detected.")

    return True


def validate_fact_dataset(facts, entity_registry):
    """Run all structural and semantic fact validations."""

    validate_fact_schema(facts)
    validate_entity_references(facts, entity_registry)
    validate_relationships(facts, entity_registry)
    validate_unique_facts(facts)

    return True
