# Dataset Documentation

No data files are stored here. This document explains which dataset the project used and how to obtain and rebuild it.

## Dataset Name

**FEVER (Fact Extraction and VERification), version 1.0**

## Dataset Description

FEVER contains 185,445 claims written by altering sentences from Wikipedia. Annotators then labeled each claim without knowing which sentence it came from. Claims labeled `SUPPORTS` or `REFUTES` include pointers to the Wikipedia sentences that justify the label. `NOT ENOUGH INFO` (NEI) claims have no evidence.

The project used the `train` and `paper_dev` splits. It did not use `labelled_dev`, the unlabelled splits, FEVER 2.0, or `paper_test`.

## Original Dataset Source

| Resource | Location |
|---|---|
| Project page | [fever.ai/dataset/fever.html](https://fever.ai/dataset/fever.html) |
| Hugging Face copy | [fever/fever](https://huggingface.co/datasets/fever/fever), branch `refs/convert/parquet` |
| Paper | [doi:10.18653/v1/N18-1074](https://doi.org/10.18653/v1/N18-1074) |

> J. Thorne, A. Vlachos, C. Christodoulopoulos, and A. Mittal, "FEVER: a Large-scale Dataset for Fact Extraction and VERification," *Proc. NAACL-HLT 2018*, pp. 809-819.

## Download Instructions

No manual download is required. The notebooks fetch these files:

| File | Used for | Notebook |
|---|---|---|
| `v1.0/train/0000.parquet`, `v1.0/paper_dev/0000.parquet` (Hugging Face) | Inspection | [01](../notebooks/01_inspect_fever.ipynb), [02](../notebooks/02_extract_evidence.ipynb) |
| `wiki_pages/partial-wikipedia_pages/0000` to `0009.parquet` (Hugging Face) | Evidence sentences | [02](../notebooks/02_extract_evidence.ipynb) |
| [`train.jsonl`](https://fever.ai/download/fever/train.jsonl), [`paper_dev.jsonl`](https://fever.ai/download/fever/paper_dev.jsonl) (fever.ai) | Corrected evidence pointers | [02](../notebooks/02_extract_evidence.ipynb) |
| [`wiki-pages.zip`](https://fever.ai/download/fever/wiki-pages.zip) (fever.ai, June 2017 Wikipedia dump) | Pages missing from the partial collection | [02](../notebooks/02_extract_evidence.ipynb) |

Run notebooks 02 to 05 in order to rebuild the processed data.

## Features and Labels

**Raw columns:** `id`, `label`, `claim`, `evidence_annotation_id`, `evidence_id`, `evidence_wiki_url`, `evidence_sentence_id`. The tables hold one row per evidence sentence, so one claim can span several rows.

**Final columns**, with one row per claim:

| Column | Type | Description |
|---|---|---|
| `id` | int | FEVER claim identifier |
| `claim` | str | Claim text |
| `evidence` | str | One or more evidence sentences joined together |
| `label` | str | `SUPPORTS`, `REFUTES`, or `NOT ENOUGH INFO` |
| `label_id` | int | 0, 1, or 2, in the same order |
| `evidence_source` | str | `gold` (FEVER annotation) or `tfidf` (constructed) |
| `n_sent` | int | Number of evidence sentences |

## Raw Data Inspection

| Property | Train | Validation (`paper_dev`) |
|---|---:|---:|
| Rows | 311,431 | 18,999 |
| Unique claims | 145,449 | 9,999 |
| SUPPORTS | 80,035 (55.03%) | 3,333 (33.33%) |
| REFUTES | 29,775 (20.47%) | 3,333 (33.33%) |
| NEI | 35,639 (24.50%) | 3,333 (33.33%) |
| Missing values | 0 | 0 |
| Exact duplicate rows | 6 | 0 |
| Claim texts repeated under another id | 9,904 | 256 |

## Preprocessing

1. **Repair the evidence pointers.** In the Hugging Face tables, 32,219 training claims and 2,557 validation claims had only `-1` as their sentence number. The original files showed that these pointers refer to sentence 0. The claim tables were rebuilt from the original files.
2. **Extract the evidence.** The cited pages were filtered from the Wikipedia files. The partial Hugging Face collection lacked 6,293 of the 13,558 required pages, so these were taken from the original dump. Coverage then reached 100% of pages, sentences, and `SUPPORTS`/`REFUTES` claims in both splits.
3. **Normalize the text.** Page titles use Unicode NFC. FEVER bracket tokens such as `-LRB-` were replaced with normal brackets, and repeated whitespace was collapsed.
4. **Build gold pairs.** All distinct cited sentences for a claim were joined. No claim was dropped (109,810 training and 6,666 validation).
5. **Build NEI pairs.** See the next section.
6. **Merge and tokenize.** Training pairs were shuffled with seed 42, and validation pairs were sorted by `id`. The DistilBERT tokenizer truncates each pair at 128 tokens, which cut 14,770 training pairs (10.2%) and 718 validation pairs (7.2%).

### NEI Construction

FEVER provides no evidence for NEI claims, so notebook [04](../notebooks/04_build_nei_tfidf.ipynb) constructs it:

- Sentences are ranked by TF-IDF similarity to the claim, with English stop words removed and sublinear term frequency.
- Each claim copies the sentence count and target length of a random gold example. The most similar candidates are re-ranked to prefer that length.
- Sentences under six words are excluded.
- Training and validation use separate sentence pools. The 451 pages needed by both splits are kept out of the training NEI pool.

| Check | Train | Validation |
|---|---:|---:|
| NEI claims kept | 35,638 of 35,639 | 3,331 of 3,333 |
| Mean sentences, NEI / gold | 1.87 / 1.86 | 1.63 / 1.67 |
| Mean words, NEI / gold | 50.2 / 57.4 | 41.7 / 47.4 |

The dropped claims had no sentence with any matching vocabulary.

## Train, Validation, and Test Splits

| Split | Source | Pairs | Use |
|---|---|---:|---|
| Training | `train` | 145,448 | Fine-tuning |
| Validation | `paper_dev` | 9,997 | Checkpoint selection and all reported metrics |
| Test | `paper_test` | Not loaded | Reserved; no test result exists |

The official splits were used without re-splitting. No claim `id` appears in both splits. One validation claim has the same text as a training claim.

## Data Usage and Licensing

This information comes from the dataset's public pages, not from the group's repository.

- The [Hugging Face dataset card](https://huggingface.co/datasets/fever/fever) lists the tags `cc-by-sa-3.0` and `gpl-3.0`.
- The card states that the annotations contain Wikipedia material covered by Wikipedia's copyright policy. They are offered under the terms of each source article or, where those are unavailable, under Creative Commons Attribution-ShareAlike 3.0.
- The authors also publish a [license page](https://fever.ai/download/fever/license.html).

**Needs confirmation:** the card does not explain which material the `gpl-3.0` tag covers. Check the official license before redistributing raw or processed data.
