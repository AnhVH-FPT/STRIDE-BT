# STRIDE-BT: Which Brain Tumor MRI Cases Can Be Left to the Computer?

STRIDE-BT takes the output of a classifier for brain tumor MRI (meningioma, glioma, pituitary tumor) and decides, for every patient in a new batch:

| Decision | Meaning |
|---|---|
| **ACCEPT** | the automatic label is kept |
| **DEFER** | a radiologist reads the case |
| **FLAG** | the image looks unusual compared with the calibration patients; a radiologist reads the case |

You choose a target, for example "at most 5 % of the patients may be accepted *and* wrong". STRIDE-BT finds a confidence threshold that keeps this promise with 90 % certainty, even if the new batch contains other shares of the three tumor types than the calibration patients. The new patients need no labels.

The code also answers the main question of the study: **how many labeled calibration patients are needed before such a system can accept a useful share of the cases?**

> **Research code only.** This is not a medical device and must not be used for patient care. Please read [Limits](#limits).

## Contents

1. [Try it in one minute (no data needed)](#1-try-it-in-one-minute-no-data-needed)
2. [How it works](#2-how-it-works)
3. [Installation](#3-installation)
4. [Get the data](#4-get-the-data)
5. [Reproduce the study step by step](#5-reproduce-the-study-step-by-step)
6. [Use it with your own classifier](#6-use-it-with-your-own-classifier)
7. [What is in each folder](#7-what-is-in-each-folder)
8. [Problems and solutions](#8-problems-and-solutions)
9. [Limits](#limits)
10. [References and citation](#references)

---

## 1. Try it in one minute (no data needed)

The demo uses made-up patients. It needs no MRI data, no GPU and no training.

```bash
python -m pip install "numpy<2.4" scipy "pandas<3"
python scripts/00_demo.py
```

Run all commands of this README in the main folder of the repository (the folder that contains this file). You should see:

```
Target: at most 5 % of the patients may be accepted and wrong.
Certified threshold of this batch: 0.333
Shares:  ACCEPT 95 %   DEFER 0 %   FLAG 5 %
Class shares that fit the batch (no label was used):
  Meningioma  0.46 to 0.78   (true share 0.63)
  Glioma      0.03 to 0.28   (true share 0.14)
  Pituitary   0.10 to 0.38   (true share 0.23)
Check with the hidden labels: 3 of 100 patients are accepted and wrong.
```

Open `outputs/demo/calibration.csv`, `batch.csv` and `decisions.csv` to see what goes in and what comes out.

## 2. How it works

```
MRI slices of a patient
   |   ResNet-50 (five networks), temperature scaling, mean over the slices
   v
one row per patient:  p0, p1, p2 (class probabilities)  +  density (how typical is the image?)
   |
   |--- 1. FLAG     density lower than that of 95 % of the calibration patients?  ->  FLAG
   |--- 2. GATE     far more flagged patients in the batch than expected?         ->  nobody is accepted
   |--- 3. ACCEPT   highest probability >= certified threshold?                   ->  ACCEPT, otherwise DEFER
   v
decision for every patient
```

**Where does the threshold come from?**

1. *Calibration patients* are patients with a known diagnosis that were never used to train the network.
2. The tumor types may be mixed differently in the new batch. From the predicted classes of the batch, the code computes all class shares that are plausible. It uses exact binomial confidence intervals, so no label is needed and no approximation is made.
3. For the **worst** of these plausible class shares, it tests which thresholds keep the share of "accepted and wrong" patients below the target. The lowest threshold that passes is used.
4. If no threshold passes, nobody is accepted. This is the normal and safe result when there are too few calibration patients.

**Words used in the code**

| Word | Meaning |
|---|---|
| `alpha` | the target: largest allowed share of patients that are accepted *and* wrong (0.02 or 0.05) |
| `delta` | allowed probability that the promise fails (0.10) |
| risk | the share of all patients that are accepted and wrong |
| automation | the share of all patients that are accepted |
| violation | the risk is larger than `alpha` |
| label shift | the class shares differ, but the images of each class look the same |
| acquisition shift | the images themselves look different (other scanner, noise, motion) |
| patient group / "root" | patient IDs that differ only in their last letters, for example `MR024780B` and `MR024780E`; they may belong to the same person |

## 3. Installation

You need **Python 3.11 or later** (the study used 3.13). Training (steps 2, 21 and 22) and the image tests (steps 7, 14 and 23) also need an NVIDIA GPU with CUDA. Everything else runs on the CPU.

**a) Get the code.** Use the green *Code* button on GitHub (*Download ZIP*), or `git clone` with the address shown there. Then open a terminal in the folder `STRIDE-BT`.

**b) Create a virtual environment (recommended).**

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**c) Install the packages.** Install the CUDA build of PyTorch first. If `cu128` does not fit your system, choose the right command on [pytorch.org](https://pytorch.org/get-started/locally/).

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

**d) Check the installation.**

```bash
python -c "import torch; print('GPU found:', torch.cuda.is_available())"
```

It should print `GPU found: True`.

## 4. Get the data

The study uses the public brain tumor dataset of Cheng et al.: 3,064 contrast-enhanced T1 slices of 233 patients. The images are **not** part of this repository.

1. Open <https://doi.org/10.6084/m9.figshare.1512427> and download all files (about 900 MB).
2. Put these five files into `data/raw/figshare_1512427/`. Do **not** unzip them.

```
STRIDE-BT/
  data/
    raw/
      figshare_1512427/
        brainTumorDataPublic_1-766.zip
        brainTumorDataPublic_767-1532.zip
        brainTumorDataPublic_1533-2298.zip
        brainTumorDataPublic_2299-3064.zip
        cvind.mat
```

The division into training, validation, calibration and test patients is already included in `data/splits/`, so everybody uses exactly the same patients.

## 5. Reproduce the study step by step

Run the scripts in the order of their numbers. **Every step can be stopped and started again:** run the same command, and finished parts are skipped. Long steps print a progress bar with the remaining time.

| Step | Command | Needs | Result |
|---|---|---|---|
| 1 | `python scripts/01_prepare_data.py` | the data | preprocessed images |
| 2 | `python scripts/02_train.py --split patient` | 1, GPU | 25 trained networks |
| 3 | `python scripts/03_score_slices.py` | 2 | probabilities and density of every patient |
| 4 | `python scripts/04_decide_batch.py` | 3 | decisions for an example batch |
| 5 | `python scripts/05_compare_splits.py` | 2 and 2b | slice-wise against patient-wise split |
| 6 | `python scripts/06_calibration_unit.py` | 3 | patients or slices as calibration unit |
| 7 | `python scripts/07_acquisition_shift.py` | 3, GPU | predictions on noisy and motion-corrupted images |
| 8 | `python scripts/08_compare_rules.py` | 7 | STRIDE-BT against other decision rules |
| 9 | `python scripts/09_simulate_validity.py` | 3 | check of the guarantee with a known true risk |
| 10 | `python scripts/10_sample_size.py` | 3 | **how many calibration patients are needed** |
| 11 | `python scripts/11_plot_sample_size.py` | 10 | figure of step 10 |
| 12 | `python scripts/12_root_split.py` | 3 and 2c | check with related patient IDs kept together |
| 13 | `python scripts/13_download_external.py pitnet upenn hwang` | about 90 GB of disk space | three external datasets |
| 14 | `python scripts/14_evaluate_external.py` | 13, GPU | test on the external datasets |

**Extra analyses.** Steps 15 to 23 give the remaining tables of the paper (supplementary material and robustness checks). None of them is needed for the main result.

| Step | Command | Needs | Result |
|---|---|---|---|
| 15 | `python scripts/15_wrong_patients.py` | 3 | which patients are accepted and wrong |
| 16 | `python scripts/16_unseen_class.py` | 2d | a tumor class the networks have never seen |
| 17 | `python scripts/17_cost.py` | 7 | expected cost against other deferral policies |
| 18 | `python scripts/18_label_shift_details.py` | 8 | step 8 per class mixture, with other splits and safeguards |
| 19 | `python scripts/19_sample_size_details.py` | 10, 2c | how robust the answer of step 10 is |
| 20 | `python scripts/20_weight_intervals.py` | 3 | a stronger comparison method and paired tests |
| 21 | `python scripts/21_kaggle.py` | 1, GPU, Kaggle data | the usual protocol on a public Kaggle collection |
| 22 | `python scripts/22_model_selection.py` | 1, GPU | how the network and the training recipe were chosen |
| 23 | `python scripts/23_external_variants.py` | 14, GPU | other preprocessing for the external datasets |

**Short on time?** Steps 1, 2, 3, 10 and 11 are enough for the main result. Steps 13 to 23 are optional.

Tables are written to `outputs/results/`, figures to `outputs/figures/`. Steps 6 to 20 (except 11, 13 and 16) use four processes at the same time; change this with `--jobs 2` if your computer runs out of memory.

### Step 1: prepare the data

```bash
python scripts/01_prepare_data.py
```

Unzips the files, checks that they match the included patient folds, and turns every slice into a 256 x 256 image: intensities are rescaled, the empty border around the head is removed, and the image is resized. The tumor outline of the dataset is never shown to the network.

*Output:* `data/raw/mat_files/`, `data/processed/slices_256.npz`

Step 22 also needs the slices at 384 x 384 (one candidate of the model selection uses them):

```bash
python scripts/01_prepare_data.py --size 384
```

### Step 2: train the networks

First a quick test with one network and two epochs. Its results go to `outputs_quicktest/`, so they cannot get mixed up with the real ones:

```bash
python scripts/02_train.py --folds 1 --seeds 0 --epochs 2
```

Then the main experiment:

```bash
python scripts/02_train.py --split patient
```

Two more sets of networks are needed for steps 5 and 12 (and 19):

```bash
# 2b: for step 5
python scripts/02_train.py --split slice --seeds 0 1 2
# 2c: for steps 12 and 19
python scripts/02_train.py --split root --seeds 0 1 2
```

Step 16 needs three more sets, each trained without one tumor class (75 runs in total):

```bash
# 2d: for step 16
python scripts/02_train.py --without 0
python scripts/02_train.py --without 1
python scripts/02_train.py --without 2
```

| `--split` | Division of the data | Training runs |
|---|---|---|
| `patient` | no patient is in both training and test (**main experiment**) | 5 folds x 5 seeds = 25 |
| `slice` | slices are divided at random, so slices of one patient are in both training and test; only for comparison | 5 x 3 = 15 |
| `root` | like `patient`, and related patient IDs stay together | 5 x 3 = 15 |
| `--without C` | like `patient`, but class C (0 meningioma, 1 glioma, 2 pituitary) is removed from train, val and cal; its patients stay in the test folds | 5 x 5 = 25 per class |

All these networks are ImageNet-pretrained ResNet-50 models with the same settings (`src/config.py`). The pretrained weights are downloaded automatically the first time.

*Output of each run:* `outputs/runs/<split>/fold<k>_seed<s>/` with `model.pt` (weights), `predictions.npz` (predictions for all slices) and `result.json` (settings and accuracy)

### Step 3: from slices to patients

```bash
python scripts/03_score_slices.py
```

Calibrates the probabilities, computes the density and averages everything per patient. Each patient is predicted only by networks that have never seen this patient.

*Expected:* `233 patients, 11 with a wrong label: patient accuracy 95.28 %`

*Output:* `outputs/results/patients.csv`, `outputs/scores/`

### Step 4: decide a batch

```bash
python scripts/04_decide_batch.py --alpha 0.05
```

Uses 80 % of the patient groups for calibration and makes a batch of 100 from the other patients, with more meningiomas than usual. The file `outputs/results/decisions.csv` holds the decision and the reason for every patient. For your own patients see [section 6](#6-use-it-with-your-own-classifier).

### Step 5: why the split matters

```bash
python scripts/05_compare_splits.py
```

Many papers divide the *slices* at random. Slices of the same patient look alike, so the test is then too easy. *Expected accuracy per slice:*

| Split | Accuracy |
|---|---|
| slice-wise | 98.40 % |
| patient-wise | 95.34 % |

Use the patient-wise number when you want to know how well the network works for new patients. The slice-wise number is only useful for a comparison with papers that also divided the slices.

### Step 6: calibrate on patients, not on slices

```bash
python scripts/06_calibration_unit.py
```

*Expected at `alpha` = 0.05:* calibrated on patients, the risk is above the target in 4 % of the repetitions; calibrated on slices, in 15 %.

### Step 7: simulate worse images

```bash
python scripts/07_acquisition_shift.py
```

Adds noise or patient motion (five levels each) to the raw images and predicts them again, without any new training.

### Step 8: compare decision rules

```bash
python scripts/08_compare_rules.py
```

Compares the proposed rule (`ensemble | exact`) with other certificates and other confidence scores. The names of all rules are explained at the top of the script.

*Expected under label shift at `alpha` = 0.05:*

| Rule | Patients accepted | Violation |
|---|---|---|
| `ensemble \| exact` (proposed) | 37.2 % | 2.4 % |
| `ensemble \| interval` (class-weight intervals) | 8.8 % | 0.4 % |
| `ensemble \| unweighted` (ignores label shift) | 93.2 % | 5.5 % |

The unweighted rule accepts far more patients, but it has no guarantee under label shift: steps 9 and 10 show in which situations it breaks the target. At `alpha` = 0.02 the proposed rule accepts **nobody** in this step, because about 187 calibration patients are not enough for such a strict target.

### Step 9: check the guarantee

```bash
python scripts/09_simulate_validity.py
```

In real data the true risk is unknown. Here new patients are drawn from the 233 patients, so the true risk can be calculated exactly. A valid rule may break the target in at most 10 % of the repetitions, in **every** one of the 22 class mixtures (column `worst_regime_violation`).

*Expected:* at most 2 % for `exact`, up to 44 % for `unweighted`.

### Step 10: how many calibration patients are needed?

```bash
python scripts/10_sample_size.py
```

This is the longest analysis. For a first impression use fewer repetitions (the results are less precise):

```bash
python scripts/10_sample_size.py --parts main --repetitions 220
```

*Expected for the proposed rule, target 2 %, batches of 100 patients:*

| Calibration patients | 187 | 300 | 400 | 600 | 800 | 1,200 | 1,600 |
|---|---|---|---|---|---|---|---|
| Patients accepted | 0 % | 5 % | 24 % | 49 % | 58 % | 70 % | 76 % |

The script also saves every repetition (`outputs/results/sample_size_runs.parquet`); steps 19 and 20 read it. Run both parts (the default) before step 19.

To accept at least half of the patients, about **800** calibration patients are needed. This number is uncertain (95 % bootstrap interval: 400 to more than 1,600), because only 11 of the 233 patients are classified wrongly. Treat it as a planning value and not as a proof.

More patients do **not** repair a rule that ignores label shift: in the most difficult class mixture, the unweighted rule breaks the 2 % target in 18 % of the repetitions with 187 patients, and in 99 % with 1,600.

### Step 11: draw the figure

```bash
python scripts/11_plot_sample_size.py
```

*Output:* `outputs/figures/sample_size.png` and `.pdf`

### Step 12: keep related patient IDs together

```bash
python scripts/12_root_split.py
```

Some patient IDs differ only in the last letter and have almost identical slices. The official folds of the dataset place some of them in both training and test. This step repeats the analysis with folds that keep them together. *Expected patient accuracy:* 96.14 % with the official folds and 94.85 % with the grouped folds (three seeds each).

### Steps 13 and 14: external data (optional)

```bash
python scripts/13_download_external.py pitnet upenn hwang
python scripts/14_evaluate_external.py
```

| Name | Tumor | Patients used | Source |
|---|---|---|---|
| `pitnet` | pituitary tumor | 128 | Pandit et al. 2025, [Figshare](https://doi.org/10.6084/m9.figshare.27894084) |
| `upenn` | glioblastoma | 498 | UPenn-GBM, Bakas et al. 2022, NCI Imaging Data Commons |
| `hwang` | meningioma | 91 | Hwang et al. 2022, [Zenodo](https://doi.org/10.5281/zenodo.5945963) |

Please check the license of each dataset before you use it. To test the download first, add `--limit 2` (for `pitnet` and `upenn`).

*Expected:* the networks fail on these images. Only 46 % (`hwang`), 46 % (`pitnet`) and 32 % (`upenn`) of the patients get the right label. This is an important negative result: the certificate does **not** cover images from other scanners. The script shows how far the flag and the batch gate help in this situation.

### Step 15: who is accepted and wrong?

```bash
python scripts/15_wrong_patients.py
```

Repeats 100 random divisions without shift and follows every patient: how often it is accepted, deferred or flagged. Patients are then grouped (for example "accepted and wrong", "always routed to a reader") and described by confidence, density and number of slices.

*Expected:* only 2 of the 233 patients are ever accepted while wrong.

*Output:* `outputs/results/wrong_patients.csv` (one row per patient), `wrong_patients_profile.csv` (one row per group)

### Step 16: a tumor class the networks have never seen

```bash
python scripts/16_unseen_class.py
```

Needs the networks of 2d. For each left-out class, the patients of that class play the role of a new disease. The script measures how well the confidence, the density and both together separate them from the known classes (AUROC, DeLong test with Holm correction) and how many of them are flagged or deferred.

*Expected AUROC of the combined score:* 0.83 (meningioma left out), 0.90 (glioma), 0.85 (pituitary). The criterion set before the analysis is met for 1 of the 3 classes.

*Output:* `outputs/results/unseen_class.csv`, `unseen_class.json`

### Step 17: what does deferral cost?

```bash
python scripts/17_cost.py
```

Gives every decision a cost (accepted and wrong = 1; deferred = 0.05 + the error rate of the reader) and compares the order in which STRIDE-BT defers patients with other policies at the same reading budget: entropy of the ensemble, entropy of one network, a confidence-density rule inspired by CoDoC, and learning to defer. Five cost settings, four reader accuracies and four budgets are evaluated, without shift and under the acquisition shifts of step 7.

*Expected:* the CoDoC-style rule is never cheaper than STRIDE-BT (0 of 320 cells); the entropy of one network is cheaper in all 320, the ensemble entropy in 113 and learning to defer in 38.

*Output:* `outputs/results/cost.csv`, `cost_relative.csv`

### Step 18: step 8 in more detail

```bash
python scripts/18_label_shift_details.py
```

Part `vectors` reports every one of the 21 class mixtures of step 8 separately, with a Wilson interval, and pooled with a cluster-bootstrap interval. Part `sensitivity` evaluates the same batches with another calibration split (related patient IDs never on both sides), without flag and gate, and with the risk measured on all 233 patients. It also counts batches that contain a relative of a calibration patient.

*Expected for the proposed rule at `alpha` = 0.05:* over all 21 mixtures, violation 2.4 % and automation 37.2 %; over the 8 difficult mixtures (accepting every patient would break the target), violation 6.3 % (95 % interval 3.4 to 9.5 %) and automation 36.2 %.

*Output:* `outputs/results/label_shift_per_vector.csv`, `label_shift_pooled.csv`, `label_shift_sensitivity_*.csv`, `label_shift_details.json`

### Step 19: how robust is the answer of step 10?

```bash
python scripts/19_sample_size_details.py
```

Four parts: the Monte Carlo precision of every number of step 10; step 10 again with other patient scores (three seeds only, and the networks of 2c); a closed-form planning curve of the test, compared with the simulation; and step 10 with batches that share no patient group with the calibration patients. The bootstrap of the last part is slow; `--bootstrap 50` gives a first impression.

*Expected (target 2 %, batches of 100):* about 800 patients with the scores of step 3, 600 with three seeds only, and more than 1,600 with the networks of 2c (12 instead of 11 wrong patients). Without any accepted wrong patient the test needs 299 calibration patients when the largest class weight is 2. Batches without a relative of a calibration patient can be drawn for every repetition only up to 400 patients, so the 800 cannot be checked that way.

*Output:* `outputs/results/sample_size_precision.csv`, `sample_size_scores.csv`, `sample_size_frontier*.csv`, `sample_size_disjoint*.csv`

### Step 20: a stronger comparison method

```bash
python scripts/20_weight_intervals.py
```

The class-weight intervals of Si et al. ignore that the true weights must add up to one when weighted by the calibration shares. This step adds that condition (`interval_normalized`), runs it in the settings of steps 8, 9 and 10, and compares the proposed rule with every comparison method on the same draws (McNemar test for violations, Wilcoxon test for automation, Holm correction).

*Expected:* under the label shift of step 8 at `alpha` = 0.05, the stronger intervals accept 26.9 % of the patients (the published intervals 8.8 %, the proposed rule 37.2 %). In the sample-size simulation they reach the 50 % mark at 800 patients, like the proposed rule (published intervals: 1,200 and 1,600).

Steps 18 and 20 count a batch as a violation only when its risk is larger than `alpha` (with a tolerance of 10^-12 for rounding). For the rules without a guarantee (unweighted, em, known class shares) at `alpha` = 0.02, a risk of exactly 2 of 100 patients can then fall on either side; this changes their violation rates in the third decimal, not the conclusions.

*Output:* `outputs/results/weight_intervals_*.parquet`, `weight_intervals_summary.csv`, `paired_tests.csv`

### Step 21: the usual protocol on a Kaggle collection

Many papers report about 96 to 99 % accuracy on the Kaggle collection "Brain Tumor MRI Dataset" of M. Nickparvar (four classes, including "no tumor"). This step repeats that protocol with our recipe and then checks how many test images repeat a training patient.

1. Download the collection from Kaggle (an account is needed) and unzip it so that `data/raw/kaggle_nickparvar/Training/` and `data/raw/kaggle_nickparvar/Testing/` exist.
2. Run:

```bash
python scripts/21_kaggle.py
```

It has three parts (`--parts prepare train evaluate`): preprocessing and the search for repeated images, training of five networks (seeds 0 to 4, GPU), and the evaluation.

*Expected:* about 96 % accuracy on the whole Testing folder, but only about 58 % on the images that share no patient and no near-copy with the training images. Most of the collection is made of flipped Figshare slices, so it is not an external test.

*Output:* `data/processed/kaggle_256.npz`, `kaggle_index.csv`, `outputs/runs/kaggle/`, `outputs/results/kaggle.csv`, `kaggle.json`

### Step 22: how the network was chosen

```bash
python scripts/01_prepare_data.py --size 384
python scripts/22_model_selection.py
```

Trains every candidate of the model selection: ResNet-50 with eight training recipes (R0 to R7, explained at the top of the script), ConvNeXt-T and EfficientNet-B0, at 256 or 384 pixels. They are scored on the calibration split only; no test prediction is made. The rule fixed before the search: candidates within 0.005 of the best macro-F1 are tied, and the cheapest of them is chosen. This step needs about 140 training runs. Use `--candidates RN50-R3-256 RN50-R0-256` for a part of them, and `--score-only` to score finished runs.

*Expected:* five candidates are tied; the cheapest is ResNet-50 with recipe R3 at 256 pixels, the recipe of all other steps (`src/config.py`).

*Output:* `outputs/runs/selection/`, `outputs/results/model_selection.csv`, `model_selection.json`

### Step 23: other preprocessing for the external datasets

```bash
python scripts/23_external_variants.py
```

Six variants of the external slices of step 14, all without new training: intensity harmonization to the Figshare images (b1), skull stripping with SynthStrip (b2), batch-normalization statistics estimated again on each cohort (b3), slices chosen without the tumor mask (c1), 6-mm thick slices (c2) and the head scaled like the Figshare head (c3).

Variant b2 needs the SynthStrip network. Copy `mri_synthstrip` (the Python script of the FreeSurfer SynthStrip release) as `mri_synthstrip.py`, together with the weights `synthstrip.1.pt`, into one folder, by default `~/.synthstrip` (option `--synthstrip`). Leave it out with `--variants b1 b3 c1 c2 c3`.

*Expected:* no variant repairs the external results. Balanced recall goes from 0.41 (as acquired) to between 0.12 and 0.58; the cohort and the class cannot be separated, so these numbers describe and do not prove.

*Output:* `data/processed/external_256_<variant>.npz`, `outputs/scores/external_<variant>_patients.parquet`, `outputs/results/external_variants.csv`, `external_variants.json`

## 6. Use it with your own classifier

STRIDE-BT does not need our networks. Any classifier with three classes works. Prepare two CSV files with **one row per patient**:

| Column | Calibration file | Batch file | Content |
|---|---|---|---|
| `pid` | yes | yes | patient ID (any text) |
| `label` | yes | no | true class: 0, 1 or 2 |
| `p0`, `p1`, `p2` | yes | yes | class probabilities; they must add up to 1 |
| `density` | yes | yes | any number that is **high for typical** and **low for unusual** images |

```csv
pid,label,p0,p1,p2,density
cal0000,1,0.02,0.95,0.03,0.41
cal0001,0,0.81,0.04,0.15,-1.20
```

Then run:

```bash
python scripts/04_decide_batch.py --calibration my_calibration.csv --batch my_batch.csv --alpha 0.05 --out my_decisions.csv
```

**Four rules for valid results**

1. The calibration patients must **not** have been used to train or tune the classifier.
2. One row per patient. Average the slice probabilities first; never use one row per slice.
3. The calibration patients and the new patients should come from the same kind of scanner and protocol.
4. Choose `alpha` before you look at the results.

If you have no density, write the same number (for example `0`) for every patient. Flag and gate are then switched off, and the threshold stays valid.

From Python:

```python
import pandas as pd
from src.certificate.stride import decide

decisions, summary = decide(pd.read_csv("my_calibration.csv"), pd.read_csv("my_batch.csv"), alpha=0.05)
print(summary["tau_hat"], summary["share"])
```

## 7. What is in each folder

```
STRIDE-BT/
  README.md
  requirements.txt
  scripts/                 the numbered steps; the top of every script explains input, output and options
  src/
    config.py              all settings: training recipe, alpha, delta, batch size
    paths.py               all file locations
    certificate/           THE METHOD
      stride.py              the complete decision: flag, gate, accept
      label_shift.py         which class shares are plausible for a batch
      risk_test.py           which threshold has a certified risk
    data/                  reading, preprocessing, splits, augmentation, external datasets
    training/              network and training loop
    evaluation/            patient tables, simulated shifts, comparison and simulation tools,
                           sample-size planning (planning.py), stored predictions (tables.py)
    utils/                 random seed, progress bar, parallel blocks
  data/
    splits/                included: who is in training, validation, calibration and test
    raw/                   you put the downloads here
    processed/             created by step 1
  outputs/                 created by the scripts
```

**Only interested in the method?** Read the three files in `src/certificate/`, starting with `stride.py`.

Files in `data/splits/` (one row per slice; columns `role_f1` to `role_f5` give the role in each fold):

| File | Content |
|---|---|
| `folds_5cv.csv` | patient ID, class and official fold of every slice |
| `patient_split.csv` | main experiment: the official patient-wise folds; inside the training folds about 70 % train, 15 % val, 15 % cal |
| `slice_split.csv` | random division of the slices |
| `root_split.csv` | folds that keep related patient IDs together |

To store data or results on another disk, set the environment variable `STRIDE_DATA` or `STRIDE_OUTPUTS` to the new folder.

## 8. Problems and solutions

| Message or problem | Solution |
|---|---|
| `... of 3064 .mat files are missing` | The four zip files and `cvind.mat` must be directly in `data/raw/figshare_1512427/` (see [section 4](#4-get-the-data)). |
| `Training needs a CUDA GPU ...` | The CPU build of PyTorch is installed. Run `python -m pip uninstall torch torchvision`, then step c of the installation again. |
| `CUDA out of memory` during training | Close other programs that use the GPU. A smaller `batch_size` in `src/config.py` also helps, but then the results differ from the study. |
| The computer runs out of memory in steps 6 to 14 | Add `--jobs 1` or `--jobs 2`. |
| `Run scripts/... first` or `predictions.npz is missing` | An earlier step is not finished. Run the command in the message. |
| A long step was interrupted | Run the same command again; it continues. |
| `No threshold can be certified` / everybody is deferred | This is a valid result: there are too few calibration patients for this `alpha`. Use more patients or a larger `alpha`. |
| `... checkpoint.pt was made with another recipe` | You changed `src/config.py` during a run. Undo the change or delete this file. |
| `No module named 'src'` | Start the command in the main folder of the repository. |
| `Put the Kaggle images into ...` (step 21) | Download the collection from Kaggle and unzip it into `data/raw/kaggle_nickparvar/` (see step 21). |
| `b2 needs mri_synthstrip.py and synthstrip.1.pt ...` (step 23) | Copy the two SynthStrip files into `~/.synthstrip` (see step 23), or leave b2 out with `--variants b1 b3 c1 c2 c3`. |
| `Run scripts/01_prepare_data.py first (with --size 384)` (step 22) | Run `python scripts/01_prepare_data.py --size 384`. |
| My numbers differ slightly | New trainings on another system give slightly different networks, so small differences are normal. From the same trained networks, steps 3 to 12 give the same numbers. |

## Limits

- **The guarantee covers label shift only.** It says nothing about images from other scanners, other sequences or new tumor types. Flag and gate are safety nets without a guarantee.
- **It is a statement about groups, not about a single patient.** With at least 90 % certainty, the calibration patients and the batch lead to a threshold that keeps the target. For one particular patient it promises nothing.
- **One small dataset.** All main results come from 233 patients, of whom 11 are classified wrongly. The sample sizes in step 10 are planning values.
- **"At most 5 % accepted and wrong" refers to all patients**, not only to the accepted ones.
- The goal is *not* a higher accuracy. The network is a standard ResNet-50.

## References

**Data**

- J. Cheng et al., "Enhanced performance of brain tumor classification via tumor region augmentation and partition," *PLoS ONE* 10(10), e0140381, 2015. Dataset: [10.6084/m9.figshare.1512427](https://doi.org/10.6084/m9.figshare.1512427)
- S. Bakas et al., UPenn-GBM, *Scientific Data*, 2022, [10.1038/s41597-022-01560-7](https://doi.org/10.1038/s41597-022-01560-7)
- Pandit et al., pituitary tumor MRI, *Scientific Data*, 2025, [10.1038/s41597-024-04218-8](https://doi.org/10.1038/s41597-024-04218-8)
- Hwang et al., meningioma MRI, *Journal of Imaging*, 2022. Dataset: [10.5281/zenodo.5945963](https://doi.org/10.5281/zenodo.5945963)
- M. Nickparvar, "Brain Tumor MRI Dataset," Kaggle (step 21 only)

**Methods that the code builds on**

- Learn-then-Test: Angelopoulos et al., *Annals of Applied Statistics*, 2025
- Hoeffding-Bentkus p-value: Bates et al., *Journal of the ACM*, 2021
- Class-weight intervals (comparison method): Si et al., "PAC Prediction Sets Under Label Shift," *ICLR*, 2024
- EM for class shares: Saerens et al., *Neural Computation*, 2002; bias-corrected temperature scaling: Alexandari et al., *ICML*, 2020
- Temperature scaling: Guo et al., *ICML*, 2017
- Feature density: Mukhoti et al., *CVPR*, 2023
- MC-Dropout: Gal and Ghahramani, *ICML*, 2016
- DeLong test: DeLong et al., *Biometrics*, 1988
- CoDoC (deferral to clinicians): Dvijotham et al., *Nature Medicine*, 2023; learning to defer: Mozannar and Sontag, *ICML*, 2020
- SynthStrip skull stripping: Hoopes et al., *NeuroImage*, 2022
- Adaptive batch normalization: Li et al., *Pattern Recognition*, 2018

**Citation.** The paper is in preparation; the reference will be added here after publication. If you use the data, please cite Cheng et al. (2015).
