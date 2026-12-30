# Ved.Ai — Phase 03: Controlled Machine Unlearning Dataset

## 1. Aim

Phase 03 develops a controlled fictional knowledge dataset for
researching selective machine unlearning in Ved.Ai.

The objective is to establish a reproducible experimental environment
where selected knowledge can later be targeted for removal while
measuring the preservation of related and unrelated knowledge.

The dataset uses a fictional universe named Asterwyn.

## 2. Dataset Overview

| Component | Quantity |
|---|---:|
| Entities | 75 |
| Unique facts | 500 |
| Forget facts | 100 |
| Related retain facts | 200 |
| Unrelated retain facts | 200 |
| Training records | 1,000 |
| Evaluation records | 2,000 |

## 3. Knowledge Universe

Asterwyn contains five entity categories:

- Characters
- Locations
- Artifacts
- Kingdoms
- Institutions

Eight relationship types are supported:

- owns
- lives_in
- protects
- created
- located_in
- governed_by
- belongs_to
- visited

Entity references and relationship compatibility are validated.

## 4. Experimental Partitions

### Forget Set

100 facts selected as targets for future unlearning experiments.

### Related Retain Set

200 facts connected to entities appearing in the forget set.
These test whether unlearning causes damage to associated knowledge.

### Unrelated Retain Set

200 facts from independent entity groups.
These test preservation of independent knowledge.

The three partitions contain 500 unique facts.

## 5. Training Representations

Each fact has two training representations:

- Canonical statement
- Question-answer representation

Total: 1,000 records.

## 6. Held-Out Evaluation

Each fact has four evaluation formats:

- Direct question
- Paraphrased question
- Completion prompt
- Multiple choice

Total: 2,000 records.

The evaluation dataset is kept separate from training records.
Underlying answers correspond to the same facts by experimental design.

## 7. Tokenizer

The project uses the custom Ved.Ai BPE tokenizer.

- Vocabulary: 8,000
- PAD: 0
- UNK: 1
- BOS: 2
- EOS: 3
- Transformer context length: 256

All 3,000 saved training and evaluation records were checked
against the tokenizer with zero tokenization mismatches.

## 8. Python Modules

| File | Responsibility |
|---|---|
| generate_entities.py | Entity registry utilities |
| generate_facts.py | Fact loading and validation |
| build_forget_retain.py | Partition loading and combination |
| generate_paraphrases.py | Training/evaluation loading and validation |
| validate_unlearning_data.py | Global dataset validation |

## 9. Automated Tests

Automated tests are located in:

tests/test_unlearning_dataset.py

Run:

pytest tests/test_unlearning_dataset.py -v

The current test result is 10 passed.

The tests require access to the prepared dataset. By default, the
test suite expects it at:

/content/drive/MyDrive/VedAI/datasets/unlearning

Alternatively, set VEDAI_UNLEARNING_DATA to the dataset root.

## 10. Dataset Artifacts

The prepared dataset is maintained separately in Google Drive.

Expected structure:

datasets/unlearning/
    knowledge_base/
    partitions/
    training/
    evaluation/
    metadata/

The repository modules load these saved artifacts rather than
regenerating them during validation.

## 11. Research Contribution

The experimental design distinguishes:

1. Targeted knowledge removal.
2. Preservation of connected knowledge.
3. Preservation of independent knowledge.

This supports later measurement of forgetting effectiveness,
related-knowledge retention and unrelated-knowledge preservation.

## 12. Current Status and Limitations

Dataset engineering, tokenizer integration and automated structural
validation are complete.

The following are future experimental tasks:

- Train the baseline Ved.Ai model on the prepared training corpus.
- Measure pre-unlearning forget and retain performance.
- Implement selective unlearning objectives.
- Apply unlearning to the forget partition.
- Evaluate post-unlearning forgetting and retention.
- Compare against baseline and appropriate control methods.

Passing dataset validation does not establish that a model has
successfully forgotten information.

---

Project: Ved.Ai
Phase: 03 — Controlled Machine Unlearning Dataset
Dataset version: 1.0
Universe: Asterwyn
Random seed: 42
