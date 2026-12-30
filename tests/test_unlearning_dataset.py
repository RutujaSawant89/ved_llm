"""
Automated tests for Ved.Ai Phase 03.

Run:
    pytest tests/test_unlearning_dataset.py -v

Requires the original Asterwyn dataset in Google Drive,
mounted at the configured path.
"""

import ast
import os
from pathlib import Path

import pytest
import pandas as pd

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
    validate_partition_quantities,
)

from data.unlearning.generate_paraphrases import (
    load_training_dataset,
    load_evaluation_dataset,
    validate_fact_coverage,
)

from data.unlearning.validate_unlearning_data import (
    run_global_validation,
)

from tokenizer.custom_bpe import CustomBPETokenizer


DATA_ROOT = Path(os.environ.get(
    "VEDAI_UNLEARNING_DATA",
    "/content/drive/MyDrive/VedAI/datasets/unlearning"
))

REPO_ROOT = Path(__file__).resolve().parents[1]

ENTITY_PATH = DATA_ROOT / "knowledge_base/entity_registry.csv"
FACT_PATH = DATA_ROOT / "knowledge_base/complete_500_facts.csv"
PARTITION_PATH = DATA_ROOT / "partitions"
TRAINING_PATH = DATA_ROOT / "training/training_dataset.csv"
EVALUATION_PATH = DATA_ROOT / "evaluation/evaluation_dataset.csv"

TOKENIZER_PATH = (
    REPO_ROOT / "tokenizer/artifacts/bpe_8000/tokenizer.json"
)


@pytest.fixture(scope="module")
def entities():
    return load_entity_registry(ENTITY_PATH)


@pytest.fixture(scope="module")
def facts():
    return load_facts(FACT_PATH)


@pytest.fixture(scope="module")
def partitions():
    return load_partitions(PARTITION_PATH)


@pytest.fixture(scope="module")
def training():
    return load_training_dataset(TRAINING_PATH)


@pytest.fixture(scope="module")
def evaluation():
    return load_evaluation_dataset(EVALUATION_PATH)


def test_entity_registry(entities):
    assert len(entities) == 75
    assert validate_entity_registry(entities)


def test_fact_dataset(facts, entities):
    assert len(facts) == 500
    assert validate_fact_dataset(facts, entities)


def test_partition_quantities(partitions):
    assert validate_partition_quantities(partitions)


def test_combined_partition_dataset(partitions):
    combined = combine_partitions(partitions)

    assert len(combined) == 500
    assert combined["fact_id"].is_unique


def test_partition_entity_isolation(partitions):
    combined = combine_partitions(partitions)

    forget = combined[combined["partition"] == "forget"]
    related = combined[combined["partition"] == "related_retain"]
    unrelated = combined[combined["partition"] == "unrelated_retain"]

    forget_entities = set(forget["subject_id"]) | set(forget["object_id"])
    related_entities = set(related["subject_id"]) | set(related["object_id"])
    unrelated_entities = set(unrelated["subject_id"]) | set(unrelated["object_id"])

    assert not (forget_entities & unrelated_entities)
    assert not (related_entities & unrelated_entities)
    assert forget_entities & related_entities


def test_training_dataset(training):
    assert len(training) == 1000
    assert training["training_record_id"].is_unique


def test_evaluation_dataset(evaluation):
    assert len(evaluation) == 2000
    assert evaluation["evaluation_id"].is_unique


def test_fact_coverage(training, evaluation, facts):
    assert validate_fact_coverage(
        training,
        evaluation,
        facts["fact_id"],
    )


def test_global_dataset_validation():
    result = run_global_validation(DATA_ROOT)

    assert result["status"] == "PASSED"
    assert result["entities"] == 75
    assert result["facts"] == 500
    assert result["training_records"] == 1000
    assert result["evaluation_records"] == 2000


def test_custom_bpe_tokenizer(training, evaluation):
    tokenizer = CustomBPETokenizer(str(TOKENIZER_PATH))

    assert tokenizer.vocab_size == 8000

    assert [
        tokenizer.pad_token_id,
        tokenizer.unk_token_id,
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
    ] == [0, 1, 2, 3]

    # Verify representative saved training records.
    for _, row in training.head(20).iterrows():
        actual = tokenizer.encode(row["input_text"])
        saved = ast.literal_eval(row["token_ids"])
        assert actual == saved

    # Verify representative saved evaluation records.
    for _, row in evaluation.head(20).iterrows():
        actual = tokenizer.encode(row["prompt"])
        saved = ast.literal_eval(row["token_ids"])
        assert actual == saved
