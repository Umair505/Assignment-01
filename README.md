# Problem Set 01 — Pneumonia Detection from Paediatric Chest X-Rays (CNN)

A convolutional neural network that classifies paediatric chest X-ray images (anterior-posterior
view) as `NORMAL` or `PNEUMONIA`.

| | |
|---|---|
| **Notebook** | `pneumonia_cnn_classification.ipynb` |
| **Framework** | PyTorch + torchvision |
| **Environment** | Google Colab, GPU runtime (T4) |
| **Task** | Binary image classification |
| **Positive class** | `PNEUMONIA` (label 1) |

---

## 1. Dataset

JPEG chest X-rays from paediatric patients aged one to five years, acquired as part of routine
clinical care. The archive ships pre-split into three folders, each with one subfolder per class:

```
chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

Section 2 of the notebook prints the exact per-split, per-class counts from the mounted copy rather
than relying on documented figures.

### Two problems the folder layout hides

The audit in Section 2 surfaces two issues that the directory structure gives no hint of, and both
change the design of the rest of the pipeline:

**1. The provided `val` folder holds only 16 images** (8 per class). A validation accuracy computed
over 16 samples moves in 6.25 percentage-point steps. It cannot discriminate between a model at
94% and one at 96%, so it is unusable for epoch selection, early stopping or hyperparameter
choices. Using it would mean selecting a checkpoint essentially at random.

**2. The training split is imbalanced** at roughly 3 pneumonia images per normal image. A trivial
model that always answers `PNEUMONIA` would score about 74% accuracy on that distribution. Reporting
accuracy alone would therefore make a useless model look competent.

---

## 2. Methodology

### 2.1 Validation strategy

The provided `val` folder is retained only as a final sanity check. The working validation set is
re-carved from `train` as a **stratified 15% slice**, which yields roughly 780 validation images
instead of 16 and preserves the class ratio in both halves (verified in the notebook).

An implementation detail worth stating, since it is where this pattern usually goes wrong:
augmentation must apply to the training indices but **not** to the validation indices, even though
both come from the same directory. Two `ImageFolder` instances are built over `train` — one with the
augmenting transform, one with the deterministic transform — and the same split indices are applied
to each. `ImageFolder` enumerates files deterministically, so index `i` refers to the same file in
both instances, and `Subset` then selects training samples from the augmented view and validation
samples from the clean view.

### 2.2 Preprocessing

| Step | Setting | Reason |
|---|---|---|
| Resize | `128 × 128` | Source resolutions vary file to file; convolutions need a fixed shape |
| ToTensor | — | Scales pixels to `[0, 1]` |
| Normalize | `mean=0.5, std=0.5` | Maps to `[-1, 1]`, centred inputs for faster convergence |

The images are stored in single-channel `L` (grayscale) mode. `ImageFolder` converts them to RGB,
so the network receives three identical channels. This keeps the conventional 3-channel convolution
stack; collapsing to one channel is a legitimate optimisation and is listed under future work.

### 2.3 Augmentation — and the one transform deliberately left out

Augmentation is applied **to the training set only**. The validation and test sets use the
deterministic transform, otherwise reported scores would vary with random draws.

| Transform | Setting | Clinical justification |
|---|---|---|
| `RandomRotation` | ±10° | Patient tilt during acquisition |
| `RandomAffine` (translate) | ±5% | Framing and centring differences |
| `ColorJitter` | brightness/contrast 0.15 | Exposure differences between machines |

**`RandomHorizontalFlip` is intentionally excluded.** A chest X-ray in AP view has fixed anatomical
laterality — the heart sits on the patient's left, the liver on the right. Mirroring produces an
anatomy that does not occur in a clinic (it would correspond to *situs inversus*, a rare congenital
condition) and trains the model to discard side information that a radiologist actively uses. Only
transformations a real acquisition could plausibly produce are used.

### 2.4 Class imbalance

Handled with **inverse-frequency class weights** inside `CrossEntropyLoss`:

```
weight_c = N / (C · n_c)
```

where `N` is the number of training images, `C` the class count and `n_c` the count of class `c`.
The minority class `NORMAL` therefore contributes more per sample, and the weights average to
approximately 1 so loss magnitudes stay comparable to the unweighted case.

Weighting was preferred over oversampling because it leaves the number of gradient steps per epoch
unchanged and does not duplicate images, which would amplify any artefact present in the minority
class.

### 2.5 Architecture

Three `Conv2d → BatchNorm2d → ReLU → MaxPool2d` blocks, then a dropout-regularised classifier head.

| Stage | Output shape |
|---|---|
| Input | `3 × 128 × 128` |
| Block 1 — Conv(3→32) | `32 × 64 × 64` |
| Block 2 — Conv(32→64) | `64 × 32 × 32` |
| Block 3 — Conv(64→128) | `128 × 16 × 16` |
| Flatten | `32768` |
| Linear + ReLU + Dropout(0.4) | `128` |
| Linear | `2` logits |

Design notes:

- **BatchNorm** after each convolution stabilises training at `lr = 0.001` and lets the network
  converge within 15 epochs without learning-rate scheduling.
- **Dropout sits in the classifier head**, not between convolutions, because that is where the
  parameter count concentrates and where overfitting begins.
- **No softmax in `forward`.** `CrossEntropyLoss` expects raw logits and applies log-softmax
  internally; adding a second softmax would flatten the gradients.

### 2.6 Training

| Hyperparameter | Value |
|---|---|
| Loss | `CrossEntropyLoss(weight=class_weights)` |
| Optimizer | `Adam` |
| Learning rate | `0.001` |
| Epochs | `15` |
| Batch size | `32` |
| Seed | `42` (Python, NumPy, PyTorch) |

Per-batch order is `zero_grad → forward → loss → backward → step`. Gradients are cleared first
because the values in `.grad` belong to the previous step and PyTorch accumulates rather than
overwrites them.

**Model selection:** the weights from the epoch with the highest validation accuracy are
checkpointed to disk and reloaded before test evaluation. Reporting the final epoch would mean
reporting whichever epoch happened to be last, overfitted or not.

### 2.7 Evaluation

The test folder is never touched during training, split construction or model selection. Reported
metrics:

- Overall accuracy
- Per-class precision, recall and F1 (`classification_report`)
- Confusion matrix, read in terms of false negatives and false positives
- ROC curve and ROC-AUC
- Precision-recall curve and average precision
- A threshold sweep from 0.05 to 0.95

### 2.8 Threshold tuning

The 0.5 cut-off is an artefact of `argmax`, not a clinical decision. The two error types carry very
different costs:

| Error | Consequence |
|---|---|
| False positive — healthy child flagged | Unnecessary review. Inconvenient. |
| False negative — pneumonia missed | Child discharged as healthy. Potentially dangerous. |

For a screening model the figure to protect is therefore **recall on `PNEUMONIA`**. The notebook
sweeps the decision threshold on `P(PNEUMONIA)` and selects the operating point with the highest
precision that still meets a stated requirement of **recall ≥ 0.97**, falling back to the best-F1
point if no threshold reaches that target. The default and tuned operating points are reported
side by side so the precision paid for the recall gain is visible.

---

## 3. How to Run

1. Upload the `chest_xray` folder to Google Drive.
2. Open `pneumonia_cnn_classification.ipynb` in Google Colab.
3. Set **Runtime → Change runtime type → GPU**.
4. In Section 2, set `DATASET_ROOT` to the folder that directly contains `train`, `test` and `val`:
   ```python
   DATASET_ROOT = "/content/drive/MyDrive/chest_xray"
   ```
5. **Runtime → Run all.**

The path check in Section 2 prints `True` for each split if `DATASET_ROOT` is correct. Training
takes roughly 10–15 minutes on a T4. The best checkpoint is written to
`/content/best_pneumonia_cnn.pt`.

**Dependencies** are pre-installed in Colab: `torch`, `torchvision`, `scikit-learn`, `pandas`,
`numpy`, `matplotlib`, `pillow`.

---

## 4. Findings

> Fill this table from the executed run. The same table appears in Section 14 of the notebook.

| Metric | Value |
|---|---|
| Best validation accuracy (epoch) | |
| Test accuracy @ threshold 0.50 | |
| `PNEUMONIA` recall @ 0.50 | |
| `PNEUMONIA` precision @ 0.50 | |
| `NORMAL` recall @ 0.50 | |
| ROC AUC | |
| Average precision | |
| Selected threshold | |
| Test accuracy @ selected threshold | |
| `PNEUMONIA` recall @ selected threshold | |
| False negatives @ selected threshold | |

### What to discuss alongside the numbers

**Overfitting.** Compare the training and validation curves in Section 9. If training loss keeps
falling while validation loss turns upward, note the epoch where the two diverge — that is the point
the checkpoint logic protects against.

**Which class is harder.** The test split is imbalanced in the same direction as `train`. Check the
per-class recall in the classification report: `NORMAL` recall is typically the weaker of the two
here, which means healthy children are the group more often misclassified. Discuss whether class
weighting narrowed that gap.

**Cost of the default threshold.** Report the false-negative count at 0.50, the count at the
selected threshold, and the precision given up to remove those misses. This is the trade-off a
hospital would actually be asked to sign off on.

---

## 5. Limitations

- **Single centre, narrow age band.** Images come from one hospital and patients aged one to five.
  Performance will not transfer unchanged to adults or to other imaging equipment.
- **Resolution.** Downsampling to `128 × 128` discards fine parenchymal texture. Acceptable for a
  binary normal/pneumonia label, but it caps the achievable ceiling and would matter more for a
  bacterial-vs-viral distinction.
- **Single held-out split.** The train/test division is a fixed given, so the result is a point
  estimate with no confidence interval.
- **Not a diagnostic tool.** The softmax output is a calibration of this model against this
  training distribution, not a measure of diagnostic certainty. The model is a screening aid for a
  qualified clinician, not a replacement for one.

---

## 6. Future Work

- Collapse the input to a single grayscale channel — the three channels currently hold identical
  data and inflate the first convolution.
- Add `ReduceLROnPlateau` and early stopping on validation loss instead of a fixed 15 epochs.
- Report a stratified k-fold estimate over the combined `train` and `val` images to obtain a
  variance figure rather than a single point estimate.
- Overlay a class-activation map to confirm the network attends to lung fields rather than to image
  borders, text markers or scanner artefacts.

---

## 7. Repository Structure

```
Problem-Set-01-Pneumonia-CNN/
├── pneumonia_cnn_classification.ipynb    # Full solution, run top to bottom
└── README.md                             # This file
```
