
# CSC173 Deep Computer Vision Project Proposal
**Student:** Jann Kezia S. Alison, 2023-0040 
**Date:** December 4, 2025

## 1. Project Title 
Retake or Keep? Photo-Quality Feedback for Visually Impaired Users

## 2. Problem Statement
Blind and visually impaired people often take photos of labels, packages, or documents and send them to a remote helper or an assistance app, but they cannot see whether the photo is blurry, too dark, badly framed, or blocked by a finger. An unusable photo means waiting for a reply, being asked to retake it, and starting over. This project addresses that problem with a computer vision model that detects common quality issues in a photo before it is sent and tells the user, through text and speech, whether to keep it or retake it. The system checks image quality only, it does not read text or identify objects. The project supports accessibility and inclusion for persons with disabilities (SDG 10, Reduced Inequalities).

## 3. Objectives
- Develop and train a multi-label image classifier that detects seven photo-quality issues: blur, too bright, too dark, poor framing, obstruction, rotation, and unrecognizable content.
- Implement a complete training pipeline including data preprocessing, model training, validation, and evaluation, using the same data splits and labels for every model.
- Compare the main model (MobileNetV3-Large with transfer learning) against a classical machine learning baseline and a CNN trained from scratch, using average precision (AP), mAP, precision, recall, F1-score, and inference time.
- Analyze errors, including confusions between issues, images with multiple issues, and images where annotators disagreed.
- Build a simple application where users upload or capture a photo and receive the detected issues, a Keep or Retake recommendation, and short actionable feedback read aloud with offline text-to-speech.

## 4. Dataset Plan
- Source: VizWiz-QualityIssues (Chiu, Zhao & Gurari, CVPR 2020), https://vizwiz.org/tasks-and-datasets/image-quality-issues
  - 39,181 photos taken by blind people: 23,431 training, 7,750 validation, and 8,000 test images. The test labels are not public, so the official validation set will serve as this project's test set, and the official training set will be split 85% / 15% into training and validation.
- Classes: Blur, Too bright, Too dark, Poor framing, Obstruction, Rotation, and Unrecognizable (7 labels, one image can have several).
- Acquisition: Download the official training and validation image archives and the annotation files from the VizWiz website directly into Google Colab, then resize the images to 224×224 and cache them in Google Drive.

## 5. Technical Approach
- Architecture sketch: Photo (upload or camera) → resize to 224×224 → CNN → 7 sigmoid outputs (one probability per issue) → per-label thresholds chosen on validation data → Keep / Retake decision → feedback text → text-to-speech
- Model:
  - Main: MobileNetV3-Large pre-trained on ImageNet, with a new head (global average pooling → dropout → 7-unit sigmoid layer), trained with binary cross-entropy in two stages: frozen backbone first, then fine-tuning of the top layers with a small learning rate.
  - Baselines: (1) classical features computed with OpenCV (e.g., sharpness, brightness statistics, edge density near borders) with one logistic regression classifier per label; (2) a small CNN trained from scratch.
  - Additional comparison: EfficientNetB0 with the same training recipe.
  - Application: Gradio interface with offline text-to-speech (eSpeak NG).
- Framework: TensorFlow/Keras, the framework used in the course activities, which provides ready-to-use pre-trained MobileNetV3 and EfficientNet models; scikit-learn and OpenCV for the classical baseline.
- Hardware: Google Colab, using a T4 GPU when available for training; CPU for data preparation, evaluation, and the application.

## 6. Expected Challenges & Mitigations
- Challenge: Class imbalance (some issues, such as rotation or obstruction, are much rarer than others)
  - Solution: Use AP and F1 instead of accuracy, choose a separate decision threshold for each label on the validation set, and optionally weight rare labels more in the loss.
- Challenge: Noisy labels, since crowd workers often disagree
  - Solution: Use majority voting (≥3 of 5) and repeat the evaluation with a ≥2-vote rule; analyze errors by vote count.
- Challenge: Augmentation that creates the very flaws being detected
  - Solution: Use only horizontal flips and mild crops, with no brightness, blur, or rotation changes.
- Challenge: Large dataset and limited Colab time
  - Solution: Download once, cache resized images in Google Drive, use transfer learning, and save checkpoints after every improved epoch.
