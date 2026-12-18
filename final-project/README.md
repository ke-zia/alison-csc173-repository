# Retake or Keep? Photo-Quality Feedback for the Visually Impaired
**CSC173 Intelligent Systems Final Project**  
*Mindanao State University - Iligan Institute of Technology*  
**Student:** Jann Kezia S. Alison, 2023-0040  
**Semester:** AY 2026-2027 Sem 1  
[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://python.org) [![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange)](https://tensorflow.org) [![Gradio](https://img.shields.io/badge/Gradio-app-yellow)](https://gradio.app)

## Abstract
People who are blind often photograph an object and send the photo to someone who can describe it. If the photo is blurry, dark, or blocked by a finger, they only find out after waiting for a reply. *Retake or Keep?* checks the photo first. It detects six quality flaws (blur, too bright, too dark, poor framing, obstruction, rotation) and whether the photo is recognizable at all, then gives a KEEP or RETAKE verdict with short advice that is shown and read aloud.

The models were trained on 31,181 labeled photos from the VizWiz image quality dataset. Four models were compared on the same 7,750 test photos: logistic regression on 14 handmade features, a small CNN trained from scratch, EfficientNetB0, and MobileNetV3-Large. The best model, MobileNetV3-Large, uses soft labels, square-root class weights, and deeper fine-tuning. It reached a test mAP of 0.670 and a macro-F1 of 0.639, compared with 0.459 and 0.480 for the classical baseline. It tells 87.4% of flawed photos to retake, and its KEEP verdicts are correct 75.2% of the time. The app is a Gradio prototype with offline speech. It has not been tested with blind or low-vision users.

## Table of Contents
- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)

## Introduction
### Problem Statement
A sighted person sees a bad photo and takes another one. A blind person cannot see that the lens was covered or that the object was cut off. In this project's test set, 62.5% of the photos had at least one problem that a majority of labelers agreed on. Immediate feedback would let the user retake the photo while still holding the object.

### Objectives
- Detect six photo-quality flaws, plus whether the photo is unrecognizable, with one multi-label model
- Compare handmade image features, a CNN trained from scratch, and pretrained networks on the same test photos
- Turn the model's scores into a KEEP or RETAKE verdict with short, practical advice
- Deliver a working app that shows the feedback and reads it aloud

The app judges image quality only. It does not read text or identify objects.

![App verdicts on ten test photos](images/app_test_photos.png)
*Ten test photos with the labelers' majority labels ("true") and the app's detections. Label codes are listed under [Dataset](#dataset).*

## Related Work
- **VizWiz image quality dataset [1]:** photos taken by blind people with crowd votes on quality flaws and recognizability. This project uses its images and labels.
- **MobileNetV3 [2]:** a network designed for mobile-phone CPUs. It is the backbone of the final model.
- **EfficientNet [3]:** the source of the EfficientNetB0 comparison model.
- **Grad-CAM [4]:** heatmaps that show which image regions raised a score. Used here for error analysis.
- **This project's focus:** joining flaw detection to a spoken verdict and advice, and measuring what wrong verdicts mean for the user.

## Methodology
### Dataset
- **Source:** [VizWiz image quality issues](https://vizwiz.org/tasks-and-datasets/image-quality-issues/). 31,704 images were downloaded, and 31,181 of them had labels.
- **Labels:** five crowd workers voted on each photo. A problem counts as present when at least 3 of 5 flagged it.
- **Split:** 19,685 train / 3,455 validation / 7,750 test. The official test labels are hidden, so the official *validation* set is the test set here. The train and validation sets were split 85/15 from the official training set, stratified by the rarest label.
- **Leak check:** 240 identical images (same MD5 hash) appeared in both official sets. The 291 matching training rows were removed.
- **Preprocessing:** whole image resized to 224x224 with no cropping, saved as JPEG at quality 95. The app repeats the same steps for new photos.
- **Augmentation (training only):** horizontal flip and a mild random crop (90-100% of the image). Blur, brightness, and rotation changes were left out because they would create the flaws being detected.

| Code | Problem | Photos (3+ votes) | Share |
|------|---------|------------------:|------:|
| FRM | Poor framing | 11,104 | 35.6% |
| BLR | Blur | 9,014 | 28.9% |
| ROT | Rotation | 3,284 | 10.5% |
| UNR | Unrecognizable | 2,885 | 9.3% |
| DRK | Too dark | 882 | 2.8% |
| BRT | Too bright | 727 | 2.3% |
| OBS | Obstruction | 505 | 1.6% |

![Images per label](images/label_counts.png)

### Architecture
```
Photo -> 224x224 RGB -> MobileNetV3-Large (ImageNet weights)
      -> global average pooling -> dropout 0.3 -> Dense(7, sigmoid)
      -> compare each score with its own threshold
      -> KEEP / RETAKE + advice -> eSpeak NG speech
```
- **Backbone:** MobileNetV3-Large, 3,003,079 parameters including the new head
- **Head:** seven independent sigmoid outputs, so one photo can have several problems
- **Thresholds:** one per problem, chosen to maximize F1 on the validation set (median of 200 bootstrap resamples)
- **Verdict:** RETAKE if any of the seven scores reaches its threshold, otherwise KEEP

| Model | Description |
|-------|-------------|
| A: Classical + LR | 14 handmade features (sharpness, brightness, edges, color) with one logistic regression per label |
| B: Small CNN | Four convolution blocks trained from scratch, 241,735 parameters |
| EfficientNetB0 | ImageNet weights, two-stage training, 4,058,538 parameters |
| **MobileNetV3-Large** | ImageNet weights, two-stage training with soft labels and class weights. Used by the app |

**Training settings**

| Parameter | EfficientNetB0 | MobileNetV3-Large |
|-----------|------|------|
| Batch size | 32 | 32 |
| Optimizer | Adam | Adam |
| Training target | Hard 0/1 labels | Soft labels (votes / 5) |
| Positive class weights | None | (negatives / positives)^0.5, capped at 10 |
| Stage 1 (head only) | 8 epochs, LR 0.001 | Up to 8 epochs, LR 0.001 |
| Stage 2 (fine-tuning) | Top 30 layers, up to 10 epochs, LR 0.00001 | Top 60 layers, up to 20 epochs, LR 0.0001 |
| Best epoch chosen by | Validation loss | Validation PR-AUC |
| Early-stopping patience | 3 | 4, with learning-rate reduction |

BatchNormalization layers stayed frozen. The MobileNetV3-Large run stopped after 16 epochs in total, used the weights from epoch 12, and took 10.3 minutes on a Colab GPU.

### Training Code Snippet
Excerpt from notebook 06 (helper functions are in `rok_common.py`):
```python
model = rc.build_transfer_model("mobilenetv3")

# Stage 1: train the new head only
rc.compile_model(model, learning_rate=1e-3, pos_weight=POS_WEIGHT)
h1, minutes1 = rc.train(model, train_ds, val_ds, epochs=8, run_name=RUN + "_stage1",
                        monitor="val_pr_auc", patience=4)

# Stage 2: fine-tune the top 60 layers
rc.unfreeze_top_layers(model, 60)
rc.compile_model(model, learning_rate=1e-4, pos_weight=POS_WEIGHT)
```

## Experiments & Results
### Metrics
All numbers are from the same 7,750 test photos.

| Model | mAP | Macro-F1 | Retake recall | Keep precision | CPU time per image | File size |
|-------|----:|----:|----:|----:|----:|----:|
| A: Classical + LR | 0.459 | 0.480 | 0.915 | 0.575 | 16.7 ms | under 0.1 MB |
| B: Small CNN | 0.491 | 0.498 | 0.812 | 0.614 | 108.8 ms | 3.0 MB |
| EfficientNetB0 | 0.616 | 0.594 | 0.866 | 0.710 | 535.4 ms | 29.0 MB |
| **MobileNetV3-Large (final)** | **0.670** | **0.639** | **0.874** | **0.752** | **310.8 ms** | **32.6 MB** |

- **mAP:** how well flawed photos are ranked above good ones, averaged over the seven problems
- **Retake recall:** share of flawed photos that were told RETAKE
- **Keep precision:** share of KEEP verdicts that were correct

**Final model, per problem**

| Problem | Test photos | Threshold | AP | Precision | Recall | F1 |
|---------|----:|----:|----:|----:|----:|----:|
| Blur | 2,318 | 0.33 | 0.832 | 0.711 | 0.795 | 0.751 |
| Too bright | 200 | 0.81 | 0.504 | 0.524 | 0.485 | 0.504 |
| Too dark | 219 | 0.87 | 0.745 | 0.775 | 0.612 | 0.684 |
| Poor framing | 2,825 | 0.42 | 0.681 | 0.571 | 0.828 | 0.676 |
| Obstruction | 116 | 0.78 | 0.549 | 0.587 | 0.526 | 0.555 |
| Rotation | 845 | 0.63 | 0.561 | 0.559 | 0.580 | 0.569 |
| Unrecognizable | 751 | 0.56 | 0.820 | 0.674 | 0.799 | 0.731 |

![Average precision per label](images/ap_per_label.png)

**Wrong verdicts from the final model**

| Outcome on the test set | Photos | Share |
|-------|----:|----:|
| Good photos told RETAKE | 1,059 of 2,903 | 36.5% |
| Flawed photos told KEEP | 609 of 4,847 | 12.6% |
| Clearly flawed photos (4+ votes) told KEEP | 241 of 3,136 | 7.7% |

**Label sensitivity:** with a looser rule of 2+ votes, the final model scored an mAP of 0.710 and the four models kept the same order.

![Validation PR-AUC during training](images/learning_curves_all.png)

### Demo
[Retake or Keep Demo](https://youtu.be/X3c6AZmNT38)

**How to use the app**
1. Upload a photo or take one with the camera.
2. Press **Check my photo**.
3. Read or listen to the verdict and advice. The speech plays automatically.
4. Press **Speak the feedback again** to replay it.
5. Open **Details** to see all seven scores, their thresholds, and which ones were detected.

## Discussion
- **Strengths:** both pretrained models (mAP 0.616 and 0.670) scored well above the small CNN (0.491). Obstruction went from an AP of 0.055 with the small CNN to 0.549 with MobileNetV3-Large, with only 327 positive training photos.
- **Trade-off:** lower thresholds would catch more flawed photos but reject more good ones. The current thresholds maximize F1, not safety for the user.
- **Borderline photos:** errors peak where 2 or 3 of 5 workers flagged a problem. These cases are about 14% of all photo-label decisions but 56% of the mistakes.
- **Confusion between flaws:** when the model missed an obstruction, it flagged poor framing in 78% of those photos.

![Model score and worker votes](images/error_vs_votes.png)

![Grad-CAM examples](images/gradcam_examples.png)

**Limitations**
- The app has not been tested with blind or low-vision users.
- 36% of good photos (1,059 of 2,903) are still told RETAKE, and about 1 in 4 KEEP verdicts is wrong.
- Too bright and obstruction are missed about half of the time (recall 0.485 and 0.526).
- The training choices for MobileNetV3-Large were not tested one at a time, so their separate effects are unknown.
- EfficientNetB0 and MobileNetV3-Large used different training settings, so the gap between them is not only due to the network.
- Training images kept their stored orientation, while Gradio rotates uploads using the photo's EXIF tag. About 9% of a 500-photo sample had such a tag, so some phone photos may reach the model in a different orientation than in training.
- The app runs from a notebook and needs an internet connection when hosted on Colab.

## Ethical Considerations
- **Bias:** labels come from crowd workers, not from the blind photographers, and rare flaws have few examples. Performance is uneven across problems.
- **Privacy:** users may photograph private items such as mail or medicine. With Colab and a public Gradio link, photos are sent to a remote server, so avoid sensitive photos in that setup. Speech is generated offline on the machine that runs the app.
- **Misuse and over-trust:** KEEP means only that no listed problem was detected. It does not mean the photo is safe to rely on, for example for reading a medicine label.
- **Accessibility claims:** no claim is made that the app helps blind users until it has been tested with them.

## AI-Use Declaration
I used generative AI tools in this project:

- **ChatGPT:** helped me analyze the task and plan what to do.
- **Claude:** helped me debug.

## Conclusion
The project delivers a working prototype that detects six photo flaws, judges whether the photo is recognizable, and speaks its advice. The pretrained models clearly outperformed the simpler ones, and MobileNetV3-Large reached the best test mAP, 0.670. Future directions:
- Test the app with blind and low-vision users
- Set the thresholds by the cost of each mistake, so fewer flawed photos are told KEEP
- Test the training choices one at a time and collect more examples of rare flaws
- Convert the model to run directly on a phone

## Installation
### Project files

| Notebook | Purpose |
|----------|---------|
| 01 | Creates `rok_common.py`, downloads VizWiz, resizes and caches the images |
| 02 | Builds labels and splits, checks for duplicates |
| 03 | Builds and inspects the input pipeline |
| 04-05 | Baselines: classical features and small CNN |
| 06-07 | MobileNetV3-Large and EfficientNetB0 training |
| 08 | Evaluation, thresholds, and choice of the app model |
| 09 | Error analysis and Grad-CAM |
| 10 | The Gradio app with speech |

### Option 1: Google Colab (how the project was run)
1. Open the notebooks in Colab. Use a GPU runtime for notebooks 05-07.
2. Run notebooks 01-10 in order. Notebook 01 downloads about 15 GB and stores the project in `MyDrive/CSC173_RetakeOrKeep`.
3. If the trained files are already in that Drive folder, run only notebook 10. It installs Gradio and eSpeak NG, then prints a temporary public link.

### Option 2: Your own computer (app only)
1. Clone the repo and open the project folder:
   ```bash
   git clone https://github.com/ke-zia/alison-csc173-repository.git
   cd alison-csc173-repository/final-project
   ```
2. Install the dependencies with Python 3.13: `pip install -r requirements.txt`
3. Install eSpeak NG for speech. On Linux: `sudo apt-get install espeak-ng`. On Windows and macOS, the code falls back to `pyttsx3` if eSpeak NG is not found.
4. Copy these files from the project's Drive folder, keeping the same structure:
   ```
   CSC173_RetakeOrKeep/
     code/rok_common.py
     data/dataset_splits.csv
     data/images224.zip
     models/mobilenetv3_v2_final.keras
     results/deployed_model.json
     results/thresholds_mobilenetv3_v2.json
     results/preds_mobilenetv3_v2.npz
   ```
5. Set `ROK_ROOT` to that folder and `ROK_LOCAL` to any empty working folder, then open notebook 10:
   ```bash
   export ROK_ROOT="/path/to/CSC173_RetakeOrKeep"
   export ROK_LOCAL="/path/to/rok_local"
   jupyter notebook
   ```
   In Windows PowerShell, use `$env:ROK_ROOT = "C:\path\to\CSC173_RetakeOrKeep"` and the same form for `ROK_LOCAL`.
6. Run all cells. The app opens at `http://127.0.0.1:7860`.

**Notes**
- The trained model is not included in the notebook or results ZIP files. Take it from the Drive folder or retrain it with notebook 06.
- Notebook 10 checks file dates (model, then predictions, then thresholds). If copying changed the dates and the check fails, restore that order, for example with `touch`.
- To run notebook 01 outside Colab, move `%%writefile` to the first line of its cell. Standard Jupyter rejects a comment above it.

**requirements.txt (app):**
```
tensorflow==2.21.0
gradio>=6.0,<7
numpy>=2.1
pandas>=2.2.3
pillow>=11.0
matplotlib>=3.10
notebook>=7.0
pyttsx3>=2.90; sys_platform != "linux"
```
Training and evaluation also need `scikit-learn`, `joblib`, `opencv-python-headless`, and `tabulate`. They are listed as optional lines in `requirements.txt`.

## References
[1] T.-Y. Chiu, Y. Zhao, and D. Gurari, "Assessing Image Quality Issues for Real-World Problems," CVPR, 2020.  
[2] A. Howard et al., "Searching for MobileNetV3," ICCV, 2019.  
[3] M. Tan and Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," ICML, 2019.  
[4] R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization," ICCV, 2017.  

## GitHub Pages
View this project site: [https://ke-zia.github.io/alison-csc173-repository/final-project/](https://ke-zia.github.io/alison-csc173-repository/final-project/)