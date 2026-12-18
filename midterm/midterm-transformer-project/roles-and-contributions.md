# Roles and Contributions

## Scope

This document describes how Group 8 divided the project work. 

## Team Members

| Member | Name | Main responsibility |
|---|---|---|
| Member 1 | Sheldon Enario | Data foundations and Wikipedia evidence |
| Member 2 | Kristelle Ybanez | NEI construction, final dataset, and tokenization |
| Member 3 | Jann Kezia Alison | Training, evaluation, and error analysis |

NEI refers to the `NOT ENOUGH INFO` class.

## Individual Roles and Responsibilities

### Member 1: Sheldon Enario

- Set up the shared Drive folder and the Colab environment.
- Load and inspect the FEVER training and validation splits.
- Extract the cited Wikipedia sentences and report evidence coverage.
- Build the gold `SUPPORTS` and `REFUTES` pairs.
- Review evidence-related errors and verify the final pipeline in a fresh runtime.

### Member 2: Kristelle Ybanez

- Build the NEI examples with TF-IDF, using separate pools for training and validation.
- Coordinate the manual NEI audit.
- Merge the gold and NEI data, encode the labels, and check data quality.
- Tokenize the pairs and report truncation.
- Analyze NEI errors and, optionally, run a claim-only baseline.

### Member 3: Jann Kezia Alison

- Create the toy dataset used to test the pipeline early.
- Build the training notebook, including metrics, checkpoints, and resume logic.
- Run the smoke tests and the full fine-tuning.
- Evaluate the model and produce the metrics, classification report, and confusion matrix.
- Build the errors table and lead the error analysis.
- Save the model and configuration, assemble the final pipeline notebook, and assemble the results report.

### Shared by All Members

- Learn the core concepts and agree on roles.
- Agree on the data contract (common columns and label order).
- Decide whether the partial Wikipedia collection was sufficient.
- Judge the 50-pair NEI audit sample.
- Review and tag errors, then write up the patterns and limitations.
- Prepare the report or slides and rehearse.
- Confirm that the test set was never used.

## Contributions to Implementation

| Area | Responsible | Output |
|---|---|---|
| Environment and data inspection | Member 1 | Notebooks 00 and 01 |
| Evidence extraction and gold pairs | Member 1 | Notebooks 02 and 03 |
| NEI pairs, merging, and tokenization | Member 2 | Notebooks 04 and 05 |
| Training and evaluation code | Member 3 | Notebooks 06 and 07 |
| Combined pipeline | Member 3; verification by Member 1 | Notebook 99 |

## Contributions to Experiments and Evaluation

| Activity | Responsible | Recorded outcome |
|---|---|---|
| Fine-tuning and validation metrics | Member 3 | Four full runs, reported in [results.md](results.md) |
| NEI audit | All members as judges | 50 pairs judged; 6 not neutral |
| Error review: `SUPPORTS` and `REFUTES` | Member 1, about 30 errors | 30-row sheet |
| Error review: NEI | Member 2, about 30 errors | 30-row sheet |
| Error review: highest-confidence errors | Member 3, about 30 errors | 30-row sheet |
| Error review: additional random sample | Member 3 | 30-row sheet |

## Contributions to Documentation and Presentation

| Section | Responsible |
|---|---|
| Data selection, preprocessing, and coverage | Member 1 |
| NEI preparation, audit, and class distribution | Member 2 |
| Model and results; assembling the report | Member 3 |
| Slides and rehearsal | All members |

