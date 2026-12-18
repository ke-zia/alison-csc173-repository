# FEVER Claim Verification with DistilBERT

**CSC173 Intelligent Systems: Midterm Transformer Project**  
**Group 8:** Jann Kezia S. Alison, Kristelle Ybanez, Sheldon Enario  

## Project Overview

This project fine-tunes a pretrained Transformer, `distilbert-base-uncased`, to check a factual claim against a passage of evidence. Given a claim and a passage, the model predicts one of three labels:

| Label | Meaning |
|---|---|
| `SUPPORTS` | The evidence supports the claim |
| `REFUTES` | The evidence contradicts the claim |
| `NOT ENOUGH INFO` (NEI) | The evidence does not settle the claim |

The data comes from FEVER (Fact Extraction and VERification) [1]. The committed model reached a validation accuracy of **0.8362** and a macro-F1 of **0.8347**, against 0.3334 accuracy for always predicting one class. All reported scores are validation scores. The test set was not used.

The project covers claim *verification* only. The model does not search for evidence, which must be supplied with the claim.

## Objectives

1. Build a three-class dataset of claim-evidence pairs from FEVER and its Wikipedia collection.
2. Construct evidence for NEI claims, which have none in FEVER, without giving the class away through passage length.
3. Fine-tune DistilBERT on a free Google Colab GPU.
4. Evaluate on the validation split with accuracy, macro precision, macro recall, macro-F1, and a confusion matrix.
5. Examine misclassified examples and document the limitations they reveal.

## Methodology

```text
FEVER claims + Wikipedia pages
  -> inspect the splits and labels                          (01)
  -> extract the cited sentences, check coverage            (02)
  -> build SUPPORTS / REFUTES pairs from gold evidence      (03)
  -> build NEI pairs with TF-IDF retrieval                  (04)
  -> merge, encode labels, tokenize to 128 tokens           (05)
  -> fine-tune DistilBERT                                   (06)
  -> evaluate on validation and analyze errors              (07)
```

- **Gold evidence.** For `SUPPORTS` and `REFUTES`, every distinct sentence cited for a claim is joined into one passage.
- **NEI evidence.** Each NEI claim receives Wikipedia sentences that share weighted vocabulary with it. The number of sentences and the target length are copied from a randomly drawn gold example.
- **Model input.** The tokenizer encodes `[CLS] claim [SEP] evidence [SEP]`, truncated at 128 tokens.
- **Classifier.** A new three-way classification head is added to the pretrained encoder, and the whole model is fine-tuned.

## Dataset Overview

| Split | FEVER file | Pairs | SUPPORTS | REFUTES | NEI |
|---|---|---:|---:|---:|---:|
| Training | `train` | 145,448 | 80,035 (55.0%) | 29,775 (20.5%) | 35,638 (24.5%) |
| Validation | `paper_dev` | 9,997 | 3,333 (33.3%) | 3,333 (33.3%) | 3,331 (33.3%) |

Sources, preprocessing, and licensing are documented in [data/README.md](data/README.md).

## Models and Techniques

| Component | Role |
|---|---|
| DistilBERT (`distilbert-base-uncased`) [2] | Three-class claim-evidence classifier |
| TF-IDF with a length preference | Selects related passages for NEI claims |
| Majority-class baseline | Reference accuracy of 0.3334 |
| Length-only baseline (gradient-boosted trees) | Tests whether text length alone reveals the label |

DistilBERT is the only Transformer evaluated. The runs compared in [results.md](results.md) are repeated trainings of the same model with two or three epochs.

## Experimental Setup

| Setting | Value |
|---|---|
| Learning rate | 3e-5 |
| Epochs | 2 in the committed run; 3 in later runs |
| Batch size | 32 training, 64 evaluation |
| Maximum length | 128 tokens |
| Weight decay / warmup | 0.01 / first 6% of steps |
| Precision | FP16 mixed precision during training |
| Evaluation and checkpoints | Every 1,000 steps |
| Model selection | Checkpoint with the best validation macro-F1 |
| Seed | 42 |
| Hardware | Google Colab, Tesla T4 |

## Results Overview

| Run | Epochs | Accuracy | Macro-F1 | Validation loss |
|---|---:|---:|---:|---:|
| **A: committed result** | 2 | **0.8362** | **0.8347** | 0.5030 |
| B: pipeline run v3 | 2 | 0.8393 | 0.8383 | 0.4939 |
| C: retrained model v2 | 3 | 0.8381 | 0.8370 | 0.5593 |
| D: pipeline run v4 | 3 | 0.8433 | 0.8425 | 0.5630 |

- NEI had the lowest recall in all four runs.
- The third epoch did not give a clear gain: runs with identical settings differed by as much as the 2- and 3-epoch runs did.

The full report is in [results.md](results.md). Risks and limitations are discussed in [ethics-and-limitations.md](ethics-and-limitations.md).

## Project Structure

```text
midterm-transformer-project/
├── README.md                     Project description
├── roles-and-contributions.md    Division of work
├── requirements.txt              Python dependencies
├── data/
│   └── README.md                 Dataset documentation
├── notebooks/
│   ├── 00_setup_check.ipynb      Libraries, GPU, and Drive folders
│   ├── 01_inspect_fever.ipynb    Dataset inspection
│   ├── 02_extract_evidence.ipynb Wikipedia sentence extraction and coverage
│   ├── 03_build_gold_pairs.ipynb SUPPORTS and REFUTES pairs
│   ├── 04_build_nei_tfidf.ipynb  NEI pairs
│   ├── 05_merge_tokenize.ipynb   Merging, checks, and tokenization
│   ├── 06_train.ipynb            Smoke tests and fine-tuning
│   ├── 07_evaluate_errors.ipynb  Validation metrics and error analysis
│   └── 99_full_pipeline.ipynb    Combined pipeline and interactive demo
├── results.md                    Results report
└── ethics-and-limitations.md     Ethics and limitations
```

## Installation and Setup

The notebooks were written for **Google Colab** with a GPU runtime, and they keep data, checkpoints, and models in Google Drive.

1. Open the notebooks in Colab and select **Runtime > Change runtime type > T4 GPU**.
2. Create a folder named `fever_project` in **My Drive**. If it is shared by another member, add a shortcut to it there.
3. Run the installation cell in notebooks 00, 06, and 99. To use the recorded versions instead, upload [requirements.txt](requirements.txt) and run:

   ```bash
   pip install -r requirements.txt
   ```

Outside Colab, notebook 01 needs no changes. Notebooks 04 and 05 fall back to a local `./fever_project` folder. The others import `google.colab`, so their Drive cells must be edited, and Jupyter must be installed separately.

## How to Run the Notebooks

Run notebooks [00](notebooks/00_setup_check.ipynb) to [07](notebooks/07_evaluate_errors.ipynb) in numerical order. Each one reads files that earlier notebooks saved to Drive.

| Point to check | Detail |
|---|---|
| Epochs | Notebook 06 is now set to 3 epochs. Set `num_train_epochs=2` in `make_args` to repeat the committed run. |
| Resuming | The training cell in notebook 06 sets `last = None`, so it starts from scratch. Restore the commented line above it to resume from a checkpoint. |
| Recorded metadata | The last cell of notebook 06 and the timing cell of notebook 07 write values transcribed from Run A. Skip them when training a new model. |
| Manual review | The final cells of notebook 07 need the hand-tagged files in `results/tagged/` on Drive, which are not in the repository. |
| Full pipeline | [Notebook 99](notebooks/99_full_pipeline.ipynb) was saved with `RUN_DATA_BUILD = False` and needs the pairs from notebook 05. Setting it to `True` does **not** recreate the same dataset (see [data/README.md](data/README.md#important-notes)). |
| Demo | The last two cells of notebook 99 load a checkpoint from an earlier pipeline run. Change `MODEL_DIR` to a model that exists in your Drive. |

The trained models, processed data, and checkpoints are not included in the repository because of their size.

## References

[1] J. Thorne, A. Vlachos, C. Christodoulopoulos, and A. Mittal, "FEVER: a Large-scale Dataset for Fact Extraction and VERification," *Proc. NAACL-HLT 2018*, pp. 809-819. [doi:10.18653/v1/N18-1074](https://doi.org/10.18653/v1/N18-1074)

[2] V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," 2019. [arXiv:1910.01108](https://arxiv.org/abs/1910.01108)

[3] FEVER dataset on Hugging Face: [fever/fever](https://huggingface.co/datasets/fever/fever)

[4] DistilBERT base model on Hugging Face: [distilbert-base-uncased](https://huggingface.co/distilbert-base-uncased)
