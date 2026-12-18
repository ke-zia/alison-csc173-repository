# Results Report

All results in this report are **validation** results on `paper_dev` (9,997 claim-evidence pairs). The test split was never evaluated. NEI refers to the `NOT ENOUGH INFO` class.

## Overview of Experiments

| Experiment | Purpose | Source |
|---|---|---|
| Toy run (60 handwritten pairs) | Check that training, checkpoints, and resuming work | [Notebook 06](notebooks/06_train.ipynb) |
| Smoke run (10,000 training pairs, 1 epoch) | Check the real data and estimate training time | [Notebook 06](notebooks/06_train.ipynb) |
| Run A: 2 epochs | Committed result of the project | Files listed [below](#result-files) |
| Run B: 2 epochs, pipeline v3 | Repeat of Run A's settings in the combined pipeline | [Earlier version of notebook 99](https://github.com/CodeDotcom2/CSC173-group-8/blob/bc25ff919a1835303d21f89dbfd65c014dfeec7b/notebooks/99_full_pipeline.ipynb) |
| Run C: 3 epochs, model v2 | Effect of a third epoch | Notebooks [06](notebooks/06_train.ipynb) and [07](notebooks/07_evaluate_errors.ipynb) |
| Run D: 3 epochs, pipeline v4 | Repeat of Run C's settings in the combined pipeline | [Notebook 99](notebooks/99_full_pipeline.ipynb) |

The toy and smoke runs only test the code. The smoke run reached 0.7115 accuracy and 0.7041 macro-F1 on a 2,000-pair validation subset.

## Experimental Configuration

| Setting | Value |
|---|---|
| Model | `distilbert-base-uncased` with a new three-class head |
| Training / validation pairs | 145,448 / 9,997 |
| Learning rate, weight decay | 3e-5, 0.01 |
| Warmup | First 6% of steps |
| Batch size | 32 training, 64 evaluation |
| Maximum length | 128 tokens |
| Precision, seed | FP16 training, 42 |
| Model selection | Best validation macro-F1, checked every 1,000 steps and at the end |
| GPU | Tesla T4 |

| Run | Epochs | Steps | Best checkpoint | Training time |
|---|---:|---:|---:|---:|
| A | 2 | 9,092 | 7,000 | 17.3 min |
| B | 2 | 9,092 | 8,000 | 19.3 min |
| C | 3 | 13,638 | 12,000 | 25.4 min |
| D | 3 | 13,638 | 13,000 | 26.9 min |

Run A used slightly older versions of Transformers, Datasets, and scikit-learn than the other runs (see [requirements.txt](requirements.txt)).

## Evaluation Metrics

| Metric | Meaning in this project |
|---|---|
| Accuracy | Share of claims labeled correctly. It is easy to interpret here because the validation classes are balanced. |
| Precision | Of the claims given a label, the share that truly have it |
| Recall | Of the claims that truly have a label, the share the model found |
| F1 | Harmonic mean of precision and recall |
| Macro average | Plain mean over the three classes, so each counts equally. Macro-F1 was used to select checkpoints. |
| Validation loss | Cross-entropy on validation data. It penalizes confident mistakes more heavily. |

## Quantitative Results

### Run A (Committed Result)

| Metric | Validation score |
|---|---:|
| Accuracy | 0.8362 |
| Macro precision | 0.8367 |
| Macro recall | 0.8361 |
| Macro-F1 | 0.8347 |
| Loss | 0.5030 |
| Majority-class baseline accuracy | 0.3334 |

| Class | Precision | Recall | F1 | Claims |
|---|---:|---:|---:|---:|
| SUPPORTS | 0.8257 | 0.9226 | 0.8715 | 3,333 |
| REFUTES | 0.8448 | 0.8332 | 0.8390 | 3,333 |
| NOT ENOUGH INFO | 0.8396 | 0.7526 | 0.7937 | 3,331 |

**Confusion matrix** (rows are true labels, columns are predictions):

| True label | SUPPORTS | REFUTES | NEI |
|---|---:|---:|---:|
| SUPPORTS | **3,075** | 88 | 170 |
| REFUTES | 247 | **2,777** | 309 |
| NEI | 402 | 422 | **2,507** |

### Training Progress of Run A

| Step | Training loss | Validation loss | Validation accuracy | Validation macro-F1 |
|---:|---:|---:|---:|---:|
| 1,000 | 0.4520 | 0.6615 | 0.7513 | 0.7390 |
| 2,000 | 0.3536 | 0.5553 | 0.7885 | 0.7854 |
| 3,000 | 0.3434 | 0.5287 | 0.8142 | 0.8122 |
| 4,000 | 0.3126 | **0.4896** | 0.8247 | 0.8233 |
| 5,000 | 0.2361 | 0.5372 | 0.8216 | 0.8187 |
| 6,000 | 0.2475 | 0.5145 | 0.8288 | 0.8275 |
| **7,000** | 0.2242 | 0.5030 | **0.8362** | **0.8347** |
| 8,000 | 0.2109 | 0.5191 | 0.8323 | 0.8310 |
| 9,000 | 0.2220 | 0.5120 | 0.8327 | 0.8312 |
| 9,092 | 0.2220 | 0.5103 | 0.8328 | 0.8313 |

Training loss is the average over the preceding 100 steps. Steps 9,000 and 9,092 share one logged value because 9,000 was the last logging point.

## Model Comparison

### All Four Runs

| Run | Epochs | Accuracy | Macro precision | Macro recall | Macro-F1 | Loss | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| A (committed) | 2 | 0.8362 | 0.8367 | 0.8361 | 0.8347 | 0.5030 | 1,638 |
| B | 2 | 0.8393 | 0.8407 | 0.8392 | 0.8383 | 0.4939 | 1,607 |
| C | 3 | 0.8381 | 0.8389 | 0.8380 | 0.8370 | 0.5593 | 1,619 |
| D | 3 | 0.8433 | 0.8439 | 0.8432 | 0.8425 | 0.5630 | 1,567 |

| Class recall | Run A | Run B | Run C | Run D |
|---|---:|---:|---:|---:|
| SUPPORTS | 0.9226 | 0.9274 | 0.9247 | 0.9175 |
| REFUTES | 0.8332 | 0.8059 | 0.8158 | 0.8203 |
| NEI | 0.7526 | 0.7844 | 0.7736 | 0.7920 |

Run D has the highest score, but the comparison does not show that three epochs are better:

- Runs C and D have the same settings and seed, yet differ by 0.52 percentage points in accuracy. Runs A and B differ by 0.31 points.
- The mean accuracy of the 3-epoch runs is only 0.30 points above that of the 2-epoch runs.
- Both 3-epoch runs have a higher validation loss.

### Baselines

| Method | Accuracy | Macro-F1 |
|---|---:|---:|
| Majority class | 0.3334 | Not reported |
| Length features only | 0.3387 | 0.1850 |
| DistilBERT, Run A | 0.8362 | 0.8347 |

The length-only model sees the number of evidence sentences and the word counts of the evidence and claim. Its near-chance accuracy suggests that length does not reveal the label, which was the purpose of length matching for NEI. A claim-only baseline was planned as optional, but no result was found.

## Visualizations and Observations

### Confusion Matrix of Run A

![Confusion matrix of Run A on the validation set](https://raw.githubusercontent.com/CodeDotcom2/CSC173-group-8/986b7ef996de6f1fb1e3351190daf89f5cecc4ee/results/confusion_matrix.png)

- **NEI is the hardest class.** NEI claims account for 824 of the 1,638 errors (50.3%), split almost evenly between `SUPPORTS` (402) and `REFUTES` (422).
- **The model leans toward `SUPPORTS`.** It predicts this label 3,724 times for 3,333 true cases, which gives high recall but the lowest precision. `SUPPORTS` is also 55% of the training data, although the project did not test whether this is the cause.
- **Direct reversals are uneven.** `REFUTES` is predicted as `SUPPORTS` 247 times, against 88 times in the other direction.

The learning curves of Runs C and D are displayed in notebooks [06](notebooks/06_train.ipynb) and [99](notebooks/99_full_pipeline.ipynb). In both, training loss keeps falling in the third epoch while validation loss rises.

### Error Patterns

| Group | Run A error rate | Run C error rate | Pairs |
|---|---:|---:|---:|
| Gold evidence (SUPPORTS, REFUTES) | 12.2% | 13.0% | 6,666 |
| TF-IDF evidence (NEI) | 24.7% | 22.6% | 3,331 |
| Not truncated | 16.9% | 16.8% | 9,279 |
| Truncated at 128 tokens | 9.2% | 8.2% | 718 |
| Negated `SUPPORTS` claims | 73.1% | 69.2% | 26 |
| Negated `REFUTES` claims | 2.4% | 3.9% | 331 |

- **Truncation** is not linked to more errors overall. Truncated pairs also tend to have more evidence sentences, so this does not mean that truncation helps.
- **Negation** appears to act as a cue for `REFUTES`: 331 of the 398 negated validation claims (83.2%) carry that label. The `SUPPORTS` group has only 26 claims, so its rate is imprecise. Negation was detected by keywords, which also match titles such as *No Country for Old Men*.

### Confidence

| Confidence | Run A error rate | Run A pairs | Run C error rate | Run C pairs |
|---|---:|---:|---:|---:|
| Up to 0.50 | 53.3% | 169 | 56.0% | 75 |
| 0.50 to 0.70 | 46.2% | 902 | 49.3% | 684 |
| 0.70 to 0.90 | 32.4% | 1,398 | 37.3% | 1,141 |
| 0.90 to 0.99 | 13.9% | 4,182 | 16.8% | 3,403 |
| Above 0.99 | 2.9% | 3,346 | 5.2% | 4,694 |

Confidence is informative, since errors fall as it rises. It is also too high: wrong predictions average 0.800 confidence in Run A and 0.839 in Run C. The third epoch produced more near-certain predictions with a higher error rate among them.

### Manual Error Review

The group tagged 120 errors. The tags match Run A's review: the same counts already appeared in the notebook before Run C was trained.

| Tag | All 120 errors | 90 randomly drawn errors |
|---|---:|---:|
| Model limitation | 41 | 32 |
| Evidence incomplete | 39 | 32 |
| NEI passage not neutral | 15 | 12 |
| Label noise | 10 | 2 |
| Evidence wrong | 9 | 8 |
| Truncated | 4 | 2 |
| Ambiguous claim | 2 | 2 |

The remaining 30 errors were the model's most confident mistakes. The 90 random errors were drawn partly by class, so these counts describe the reviewed errors and are not estimates for all 1,638.

## Key Findings

1. Fine-tuned DistilBERT reached 0.8362 validation accuracy and 0.8347 macro-F1 in the committed run, far above the 0.3334 baseline.
2. The result is repeatable. Four runs fell between 0.8362 and 0.8433 accuracy.
3. NEI had the lowest recall in every run (0.7526 to 0.7920).
4. A third epoch gave no clear improvement and raised validation loss.
5. Text length alone does not explain the model's performance.
6. Supported claims that contain negation were usually misclassified.

## Interpretation of Results

The model has learned to compare a claim with a passage when the correct evidence is provided. It is less reliable at recognizing that related evidence is *insufficient*. Part of this difficulty comes from the data: 12% of the audited NEI passages actually supported or refuted their claim, so some predictions counted as errors may be reasonable.

Validation loss was lowest at step 4,000 in Run A, but macro-F1 peaked at step 7,000. Later training corrected more labels while making the remaining mistakes more confident.

The scores should be read as optimistic for real use, for two reasons:

- **Evidence is given.** `SUPPORTS` and `REFUTES` claims come with human-selected evidence. A complete system would have to find it.
- **Validation data guided model selection.** The best checkpoint was chosen on the same data used for reporting, and no test result is available as a check.

With 9,997 examples, sampling error alone gives an approximate 95% margin of ±0.7 percentage points around Run A's accuracy. This margin was calculated for this report and does not include variation between training runs.

## Result Files

The committed Run A files are in the group repository. They are linked here because this project folder does not include a `results/` directory.

| File | Contents |
|---|---|
| [metrics.json](https://github.com/CodeDotcom2/CSC173-group-8/blob/986b7ef996de6f1fb1e3351190daf89f5cecc4ee/results/metrics.json) | Overall validation metrics |
| [classification_report.txt](https://github.com/CodeDotcom2/CSC173-group-8/blob/986b7ef996de6f1fb1e3351190daf89f5cecc4ee/results/classification_report.txt) | Per-class metrics |
| [confusion_matrix.png](https://github.com/CodeDotcom2/CSC173-group-8/blob/986b7ef996de6f1fb1e3351190daf89f5cecc4ee/results/confusion_matrix.png) | Confusion matrix figure |
| [training_config.json](https://github.com/CodeDotcom2/CSC173-group-8/blob/986b7ef996de6f1fb1e3351190daf89f5cecc4ee/results/training_config.json) | Configuration, hardware, and duration |
| [training_log.csv](https://github.com/CodeDotcom2/CSC173-group-8/blob/986b7ef996de6f1fb1e3351190daf89f5cecc4ee/results/training_log.csv) | Training and validation history |

In `training_log.csv`, the last two evaluation rows were transcribed from the notebook output, and training loss is missing after step 8,000. The `data_notes` field in `training_config.json` was never filled in.
