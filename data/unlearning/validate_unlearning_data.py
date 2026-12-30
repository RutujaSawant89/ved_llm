"""
Global validation utilities for the Asterwyn dataset.

Integrates entity, fact, partition, training and evaluation
validation. Does not perform model-level unlearning evaluation.
"""

from pathlib import Path

from data.unlearning.generate_entities import (
    load_entity_registry,
    validate_entity_registry,
)

from data.unlearning.generate_facts import (
    load_facts,
    validate_fact_dataset,
)

from data.unlearning.build_forget_retain import (
    load_partitions,
    combine_partitions,
    validate_combined_partitions,
)

from data.unlearning.generate_paraphrases import (
    load_training_dataset,
    load_evaluation_dataset,
    validate_fact_coverage,
)


def run_global_validation(dataset_root):
    """
    Validate all saved Asterwyn dataset components.

    Expected directory structure:

    dataset_root/
        knowledge_base/
        partitions/
        training/
        evaluation/
    """

    root = Path(dataset_root)

    entity_path = root / "knowledge_base/entity_registry.csv"

    fact_path = root / "knowledge_base/complete_500_facts.csv"

    partition_path = root / "partitions"

    training_path = root / "training/training_dataset.csv"

    evaluation_path = root / "evaluation/evaluation_dataset.csv"

    # Load datasets using reusable modules
    entities = load_entity_registry(entity_path)

    facts = load_facts(fact_path)

    partitions = load_partitions(partition_path)

    combined = combine_partitions(partitions)

    training = load_training_dataset(training_path)

    evaluation = load_evaluation_dataset(evaluation_path)

    # Validate components
    validate_entity_registry(entities)

    validate_fact_dataset(facts, entities)

    validate_combined_partitions(combined)

    validate_fact_coverage(
        training,
        evaluation,
        facts["fact_id"],
    )

    # Check combined partitions against complete knowledge base
    if set(combined["fact_id"]) != set(facts["fact_id"]):
        raise ValueError(
            "Combined partitions do not match complete knowledge base."
        )

    if set(combined["fact_id"]) != set(
        training["fact_id"]
    ):
        raise ValueError(
            "Training dataset fact coverage mismatch."
        )

    if set(combined["fact_id"]) != set(
        evaluation["fact_id"]
    ):
        raise ValueError(
            "Evaluation dataset fact coverage mismatch."
        )

    return {
        "status": "PASSED",
        "entities": len(entities),
        "facts": len(facts),
        "partitions": len(combined),
        "training_records": len(training),
        "evaluation_records": len(evaluation),
        "partition_counts": combined["partition"].value_counts().to_dict(),
        "validation_checks": 8,
    }
