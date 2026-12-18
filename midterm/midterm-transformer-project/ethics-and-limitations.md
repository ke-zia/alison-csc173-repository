# Ethics and Limitations

This document covers the DistilBERT claim verifier trained on FEVER. It separates **confirmed limitations**, which the notebooks or results show directly, from **potential concerns**, which are reasonable but were not measured. Run names (A to D) are defined in [results.md](results.md).

## Ethical Considerations

The model labels statements as supported or refuted, and people may read such labels as judgments of truth. They are not. The model only estimates how a claim relates to the passage it is given. If that passage is wrong, outdated, or one-sided, the label will be too.

This matters because the model is wrong on about one in six validation claims (16.4% in Run A), even with suitable evidence supplied.

## Dataset Bias and Representativeness

- **Class imbalance.** Training data is 55.0% `SUPPORTS`, 20.5% `REFUTES`, and 24.5% NEI, while validation is balanced. No class weighting was used. Run A over-predicts `SUPPORTS` (3,724 predictions for 3,333 true cases), although a causal link was not tested.
- **Negation is tied to one label.** Among validation claims with a negation word, 83.2% are `REFUTES`. Run A misclassified 19 of the 26 negated claims that were actually supported. One example is "Tim Roth was not born on May 14th, 1961", labeled `SUPPORTS` although the passage says he was born on that date.
- **Label problems.** As this example shows, some gold labels look wrong. Reviewers tagged 10 of 120 errors as label noise. In training, 753 distinct claim texts carry more than one label.
- **Constructed claims.** FEVER claims were written by altering Wikipedia sentences. They are not statements collected from news or social media.

**Potential concerns**

- Topics that Wikipedia covers poorly may also be poorly represented here. The project did not measure performance by topic, region, or group of people.
- The data and model are in English only. Results should not be assumed to transfer to Filipino, Cebuano, or code-switched text.
- The evidence reflects a June 2017 Wikipedia dump, so facts that changed later may be judged against old information.

## Data Privacy and Consent

- **Real people are named.** Many claims concern real, mostly public figures, such as actors and musicians. FEVER deliberately includes false statements about them, which should not be quoted without their label.
- **Consent is not documented.** The Hugging Face dataset card leaves its section on personal and sensitive information unfilled. Whether the people named were considered is **unconfirmed**.
- **No new personal data was collected.** The notebooks use only public FEVER and Wikipedia files. The demo reads typed input and contains no code that saves it.
- **Attribution is required.** The data includes Wikipedia text under share-alike terms. See [data/README.md](data/README.md#data-usage-and-licensing).

## Model Reliability and Generalization

- **Insufficient evidence is often missed.** Run A gave a definite verdict to 824 of 3,331 NEI claims (24.7%). For a fact-checking tool this is a serious error, because it presents an unsettled claim as settled.
- **Some confident predictions are wrong.** In Run A, 13.9% of predictions with confidence between 0.90 and 0.99 were incorrect. Confidence scores should not be presented as the probability of being right.
- **Results vary between runs.** Runs C and D had the same settings and seed but differed by 0.52 percentage points in accuracy. Small differences between runs should not be treated as improvements.

**Potential concerns**

- **Performance without gold evidence is unknown.** `SUPPORTS` and `REFUTES` claims were tested with human-selected evidence. Accuracy would likely fall if a search system supplied the passages.
- **Page overlap may help the model.** Of the 1,460 pages cited in validation, 451 (30.9%) are also cited in training. Validation performance on unseen pages was not measured separately.
- **Claim-only shortcuts were not tested.** The length-only baseline rules out a strong length shortcut, but no claim-only result was found. The negation pattern suggests that claim wording gives some clues.

## Limitations of the Current Implementation

| Limitation | Evidence | Implication |
|---|---|---|
| NEI evidence is constructed | All NEI passages come from TF-IDF retrieval | NEI results partly reflect the project's own method |
| Some NEI passages are not neutral | 6 of 50 audited training passages (12%) | Some NEI labels are wrong, which affects training and possibly validation |
| The audit is small | 50 passages, none from validation | The true rate is uncertain: roughly 6% to 24% (95% Wilson interval, calculated for this report) |
| Evidence sets are merged | All cited sentences are joined into one passage | The model does not learn which sentences are sufficient |
| Passages are truncated | 7.2% of validation pairs exceed 128 tokens | Relevant text can be lost; reviewers tagged 4 of 120 errors this way |
| No evidence retrieval | Evidence must be supplied | The project is not a complete fact-checking system |


## Recommendations for Future Work

1. **Evaluate once on `paper_test`** after the model and settings are final.
2. **Improve NEI quality** by filtering passages that settle the claim, and audit validation passages as well as training ones.
3. **Run the planned claim-only baseline** to measure how much the model relies on wording.
4. **Address negation** by adding more supported claims that contain negation, then test that group separately.
