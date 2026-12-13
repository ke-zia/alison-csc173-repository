# CSC173 Deep Computer Vision Project Progress Report
**Student:** Jann Kezia S. Alison, 2023-0040  
**Date:** December 13, 2026  
**Repository:** https://github.com/ke-zia/alison-csc173-repository/tree/main/final-project  

**Project:** Retake or Keep? Photo-Quality Feedback for the Visually Impaired

## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | 31,704 VizWiz images downloaded and resized to 224×224 (0 failures); 30,890 labelled images split into train/val/test (Notebooks 01–03) |
| Initial Training | ✅ Completed | Baseline A (14 hand-crafted features + logistic regression), Baseline B (small CNN from scratch, 18 epochs), EfficientNetB0 (8 + 10 epochs) and MobileNetV3-Large (Notebooks 04–07) |
| Baseline Evaluation | ✅ Completed | All five trained configurations evaluated once on the same 7,750 test images (Notebook 08) |
| Model Fine-tuning | ✅ Completed | Final MobileNetV3-Large: 8 epochs head-only + fine-tuning stopped early at epoch 16; best epoch 12 kept (Notebook 06) |
| Error Analysis + Grad-CAM | ✅ Completed (write-up partial) | Figures and tables generated; the "observation" and "possible fix" columns of `error_observations.csv` are still empty (Notebook 09) |
| Application (Keep/Retake + TTS) | ✅ Completed | Gradio app with upload and webcam input, 7-problem detection table, offline eSpeak NG speech; automated checks passed and app launched (Notebook 10) |
| Manual app testing with my own photos | ⏳ Not Started | The 9-case test plan|

## 1. Dataset Progress
- **Total images:** 31,704 images downloaded from the official VizWiz server (23,954 train + 7,750 val) and resized to 224×224; 31,181 have quality annotations (the official test labels are hidden). After removing training images that also appear in the official validation set, **30,890 labelled images** were used.
- **Train/Val/Test split:** 64% / 11% / 25%, i.e. **19,685 / 3,455 / 7,750**. Train and val are a stratified 85/15 split of the official training set (grouped by image hash so duplicates stay together). Test is the official VizWiz validation set and was used only once, in Notebook 08. No file name or image hash overlaps between splits (checked in Notebook 02).
- **Classes implemented:** 7 labels, multi-label (one photo can have several): Blur (28.9% of images), Too bright (2.3%), Too dark (2.8%), Poor framing (35.6%), Obstruction (1.6%), Rotation (10.5%), Unrecognizable (9.3%). Each image was rated by 5 crowd workers; a label is positive when **at least 3 of 5** workers flagged it. A ≥2-vote version was kept for a sensitivity check.
- **Preprocessing applied:** whole-image resize to 224×224 (bilinear, no cropping), saved as JPEG quality 95 and cached in Google Drive (0.54 GB zip); pixel values kept at 0–255 and scaled inside each model. Augmentation (training only): random horizontal flip and a mild random crop (90–100% of the image). Brightness, blur and rotation augmentation were deliberately **not** used because they would create the very flaws the model must detect.

**Sample data preview:**
![Dataset Sample](images/dataset_sample.png)

*One training batch from Notebook 03 (Cell 5). Titles show the ≥3-vote labels (BLR = blur, FRM = framing, OBS = obstruction, BRT = too bright, UNR = unrecognizable).*

## 2. Training Progress

**Training Curves (so far)**
![Loss Curve](images/loss_curve.png)
![mAP Curve](images/map_curve.png)

*Final model (MobileNetV3-Large, Notebook 06, Cell 10 history). Epochs 1–8: only the new 7-output head is trained (backbone frozen). Epochs 9–16: the top 60 backbone layers are unfrozen and fine-tuned at learning rate 1e-4. Early stopping ended training at epoch 16 and the weights from epoch 12 were kept. The "mAP" curve is Keras' PR-AUC averaged over the 7 labels, which is the training-time version of mAP. Training loss is higher than validation loss because the training targets are soft vote fractions (e.g. 0.4), which can never be predicted with zero loss.*

**Current Metrics:** (final model at its best epoch, epoch 12)
| Metric | Train | Val |
|--------|-------|-----|
| Loss | 0.518 | 0.342 |
| mAP (PR-AUC, 7 labels) | 0.779 | 0.692 |
| Precision (macro avg.) | not computed | 0.649 |
| Recall (macro avg.) | not computed | 0.692 |

*mAP@0.5 from the template is an object-detection metric (it depends on box overlap). This project classifies whole images, so mAP here is the mean of the per-label Average Precision. Precision and recall need a decision threshold per label, which is chosen on validation data, so they were only computed for validation and test.*

**Final test results (7,750 images, Notebook 08):**
| Model | Test mAP | Macro-F1 | Retake recall | Keep precision | CPU time / image |
|-------|---------:|---------:|--------------:|---------------:|-----------------:|
| A: Classical features + logistic regression | 0.459 | 0.480 | 0.915 | 0.575 | 16.7 ms |
| B: Small CNN (from scratch) | 0.491 | 0.498 | 0.812 | 0.614 | 108.8 ms |
| EfficientNetB0 (standard recipe) | 0.616 | 0.594 | 0.866 | 0.710 | 535.4 ms |
| MobileNetV3-Large (standard recipe) | 0.630 | 0.598 | 0.899 | 0.758 | 305.7 ms |
| **MobileNetV3-Large, improved recipe (final, used in the app)** | **0.670** | **0.639** | 0.874 | 0.752 | 310.8 ms |

Per-label test results of the final model:

| Label | Positives | Threshold | AP | Precision | Recall | F1 |
|-------|---------:|---------:|---:|---------:|------:|---:|
| Blur | 2,318 | 0.33 | 0.832 | 0.711 | 0.795 | 0.751 |
| Too bright | 200 | 0.81 | 0.504 | 0.524 | 0.485 | 0.504 |
| Too dark | 219 | 0.87 | 0.745 | 0.775 | 0.612 | 0.684 |
| Poor framing | 2,825 | 0.42 | 0.681 | 0.571 | 0.828 | 0.676 |
| Obstruction | 116 | 0.78 | 0.549 | 0.587 | 0.526 | 0.555 |
| Rotation | 845 | 0.63 | 0.561 | 0.559 | 0.580 | 0.569 |
| Unrecognizable | 751 | 0.56 | 0.820 | 0.674 | 0.799 | 0.731 |

The "standard recipe" used hard 0/1 labels, monitored validation loss and fine-tuned the top 30 layers at 1e-5. The "improved recipe" used soft labels (fraction of the 5 workers who flagged each problem), square-root class weights for rare labels, a validation PR-AUC monitor, and deeper fine-tuning (top 60 layers at 1e-4 with learning-rate reduction). It was chosen for the app because it had the highest **validation** mAP (0.692 vs 0.620). Per-label thresholds were picked on the validation set by maximising F1, using the median over 200 bootstrap resamples to make them more stable. A photo gets **RETAKE** if any of the 7 scores reaches its threshold, otherwise **KEEP**.

**Application:** Notebook 10 connects the final model to a Gradio web app (photo upload or webcam → 7 scores → thresholds → Keep/Retake message → offline speech with eSpeak NG). Verified in the notebook: the app's preprocessing gives exactly the same pixels as the training pipeline (difference 0.0); re-predicting 64 validation photos matched the saved predictions (max difference 0.000001); all feedback-text tests passed; speech produced a 13.5 s WAV file; the app launched on a public Gradio link. In an end-to-end run on 10 test photos, all 10 Keep/Retake decisions were correct and audio was generated for all of them, but the exact set of problems matched the ground truth in only 4 of the 10 photos.

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Same photos in the official train and val sets (data leakage) | ✅ Fixed | Found 240 shared images by MD5 hash; removed 291 such rows from training so no image appears in two splits |
| Original 15 GB images too large for repeated Colab sessions | ✅ Fixed | Resized once to 224×224 and cached as a 0.54 GB zip in Google Drive |
| Strong class imbalance (Obstruction 1.6%, Too bright 2.3%, Too dark 2.8%) | ⏳ Partly addressed | Square-root positive weights + soft labels; Obstruction test AP rose from 0.415 to 0.549, but the rare labels still have the lowest recall (0.49–0.61) |
| Crowd workers often disagree (e.g. 19.8% of images have exactly 2 framing votes) | ⏳ Partly addressed | Soft labels use the vote fractions; ≥2-vote sensitivity check done. Most errors are still on 2–3-vote borderline photos |
| App display looked like the model picked only one problem | ✅ Fixed | Details table now always lists all 7 problems with score, threshold and Yes/No |
| Risk that the app loads a different model or thresholds than the ones evaluated | ✅ Fixed | `check_deployed_model()` re-predicts 64 photos and checks file order; result: PASSED |
| Fine-tuning starts to overfit after epoch 12 | ✅ Fixed | Early stopping + learning-rate reduction; best-epoch weights kept |
| App sometimes names the wrong problem (e.g. obstruction reported as blur) | ⚠️ Limitation | Not fixed; documented as a limitation of the final system. Error analysis: 78% of missed obstruction photos were flagged as poor framing instead; 3+-flaw photos have only 37% exact matches |
| App sometimes says KEEP for a flawed photo | ⚠️ Limitation | Not fixed; documented as a limitation of the final system. 609 of 4,847 flawed test photos (12.6%) got KEEP; 241 of 3,136 clearly flawed (≥4 votes) photos (7.7%). The improved recipe reduced false RETAKEs on good photos (1,365 → 1,059 of 2,903) but increased missed flawed photos (490 → 609) |

## 4. Next Steps (Before Final Submission)
- [ ] Run the 9-case manual test plan with my own phone photos and record the observed results
- [ ] Record 5-min demo video
- [ ] Write complete README.md with results