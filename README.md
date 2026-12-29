# UADPelvis: Unsupervised Anomaly Detection in the Female Pelvis for Real-Time MRI

Code for

> **Unsupervised Anomaly Detection of Diseases in the Female Pelvis for Real-Time MR Imaging**
> *Magnetic Resonance in Medicine*, [doi:10.1002/mrm.70698](https://doi.org/10.1002/mrm.70698) · [Article](https://onlinelibrary.wiley.com/doi/abs/10.1002/mrm.70698) · [PDF](https://onlinelibrary.wiley.com/doi/pdf/10.1002/mrm.70698)  
> Preprint: [arXiv:2602.06179](https://arxiv.org/abs/2602.06179)

This repository contains a residual variational autoencoder (ResVAE). It is trained only on **healthy** sagittal T2-weighted pelvic MRI and finds pathology as regions the model cannot reconstruct well. No disease labels are needed for training. The model runs in a single forward pass, fast enough for real-time use at the scanner (≈ 10.8 ms per slice, ≈ 92.6 frames/s on an Apple M3 GPU).

The repository provides the full workflow so you can train and evaluate the method **on your own data**:
- pre-processing
- data loading and augmentation
- training
- reconstruction
- post-processing
- threshold calibration
- evaluation
- analysis and figure scripts

No trained model weights and no patient data are distributed.

---

## Contents

1. [Method overview](#method-overview)
2. [Main results of the paper](#main-results-of-the-paper)
3. [Installation](#installation)
4. [How to store your data](#how-to-store-your-data)
5. [Workflow: step by step](#workflow-step-by-step)
6. [Configuration](#configuration)
7. [Practical notes for your own data](#practical-notes-for-your-own-data)
8. [Repository structure](#repository-structure)
9. [Training details](#training-details)
10. [Citation](#citation)
11. [License](#license)
12. [Acknowledgements](#acknowledgements)

---

## Method overview

```
 healthy T2w volumes ──► pre-processing ──► 2D sagittal slices (96×96) ──┐
 (+ DDPM synthetic slices, SSIM-filtered) ───────────────────────────────┤
                                                                         ▼
                                                     ResVAE trained on healthy anatomy
                                                                         │
 test volume ──► pre-processing ──► ResVAE reconstruction (single pass) ─┤
                                                                         ▼
                      residual |x − x̂| ──► post-processing ──► anomaly map / overlay
                                                                         │
                       threshold calibrated on independent healthy data ─┴─► binary detection
```

**Why unsupervised?** Pelvic disease looks very different from case to case: uterine myomas, adenomyosis, endometriosis, endometrial or cervical cancer, cysts and more. Labelled data for every possible abnormality cannot realistically be collected, and expert annotations disagree a lot. This model learns only what *normal* anatomy looks like. It flags any deviation, whether or not it belongs to a predefined disease class, and it places no constraints on acquisition protocol, field strength, vendor, menstrual cycle phase or age when collecting training data.

**Pre-processing:**
- Convert DICOM → NIfTI.
- Resample to 256 × 256 × 30 voxels with linear interpolation, keeping the full field of view.
- z-score normalisation, then rescaling to [0, 1].
- Crop a 96 × 96 × *n* bounding box around the uterus. The box is placed using a uterus segmentation, and *n* is the number of slices that contain uterine tissue.

**Synthetic data:**
- An unconditional DDPM, trained on the healthy slices, generates additional healthy images ([arXiv:2508.07903](https://arxiv.org/abs/2508.07903); not part of this repository).
- Synthetic images with SSIM > 0.35 to their nearest real slice are discarded to avoid memorisation.
- Synthetic slices are used for training only.

**Model:**
- Encoder and decoder with four residual blocks each (32-64-128-256 channels).
- Bilinear down- and upsampling by a factor of 2.
- 256-dimensional latent space with reparameterisation.

**Training objective:**

```
L = L1 + 0.5·(1 − SSIM) + β(epoch)·KL + 0.05·L_perceptual
```

- β is annealed linearly from 1e-5 to 1e-4 over 100 epochs.
- `L_perceptual` is the L1 distance between features of a ResNet-50 pre-trained on [RadImageNet](https://huggingface.co/Lab-Rasool/RadImageNet), using the first two residual stages weighted 0.3 and 0.15.
- Optimiser: AdamW (lr 1e-4), gradient clipping at 1.0, batch size 32.
- Early stopping after 20 epochs without improvement of the validation loss.

**Post-processing**, applied per slice:
1. Residual |x − x̂|.
2. Values below the slice's 20th percentile are set to 0.
3. Multiply by a radial Gaussian weight exp(−d² / 2r²), r = 30 px, centred on the crop.
4. Median filter (size 5).
5. Square the map.

**Operating threshold:** the 95th percentile of all anomaly scores from an independent healthy cohort. No lesion labels are used to pick it.

## Main results of the paper

Results on the public Uterine Myoma MRI Dataset (UMD, 2024), pixel level, model trained with synthetic data:

| Pathology       | Accuracy | Precision | Sensitivity | Specificity | AUC   |
|-----------------|---------:|----------:|------------:|------------:|------:|
| Uterine myoma   | 0.618    | 0.067     | 0.740       | 0.619       | 0.646 |
| Nabothian cyst  | 0.765    | 0.035     | 0.936       | 0.765       | 0.826 |
| Overall average | 0.692    | 0.051     | 0.838       | 0.692       | 0.736 |

- Synthetic augmentation raised the overall AUC from 0.709 to 0.736.
- Healthy anatomy is reconstructed much better than pathological anatomy (SSIM 0.468 vs 0.172, ΔSSIM = 0.30, p < .001). This gap is the detection signal.
- Inter-observer agreement on lesion volumes was moderate overall (ICC = 0.587). It was high for focal lesions (myoma 0.972, Nabothian cyst 0.900) and poor for diffuse disease (adenomyosis, endometrial cancer). The same prediction scored anywhere from AUC 0.490 to 0.849 depending on which annotator's mask was used.
- Across six random seeds: AUC 0.665 ± 0.017.

The accuracy/precision/sensitivity/specificity values above use the Youden-optimal threshold of each ROC curve. That threshold is chosen using the ground truth, so these numbers are retrospective. The fixed, healthy-calibrated threshold is used for Dice and FPR.

## Installation

Requirements: Python ≥ 3.9 and PyTorch ≥ 2.0. A GPU (CUDA or Apple MPS) is recommended for training; inference also runs on a CPU.

```bash
git clone https://github.com/AniKnu/UADPelvis.git
cd UADPelvis
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On first use, the perceptual loss downloads the RadImageNet ResNet-50 weights (`Lab-Rasool/RadImageNet`, `ResNet50.pt`, ~100 MB) from the Hugging Face hub. On machines without internet access (e.g. cluster nodes):
- download the file beforehand and add `--set loss.perceptual_weights_path=/path/to/ResNet50.pt` to the training command, or
- disable the term with `--set loss.perceptual_weight=0`.

All commands below are run from the repository root. Every script shows its options with `--help`.

## How to store your data

### File format and naming

- All images and masks are **NIfTI** files (`.nii.gz` or `.nii`). DICOM series can be converted by the pre-processing step.
- Files that belong together share the **same filename** and sit in different folders: an image, its uterus mask, its lesion annotation and (later) its reconstruction. For example, `images/case_001.nii.gz` ↔ `uterus/case_001.nii.gz` ↔ `lesions/case_001.nii.gz`.
- One file = one volume (scan). If a patient has several scans, put the **patient ID in the filename**, e.g. `sub-001_scan1.nii.gz` and `sub-001_scan2.nii.gz`. Then set a matching regex with `--set data.patient_regex='^(sub-[0-9]+)_'`. This keeps all scans of a patient on the same side of the train/validation split and groups them in the evaluation. Without a match, every file is treated as its own patient.
- Images must be **sagittal** acquisitions whose **third array axis is the slice axis** (`volume[:, :, k]` is the k-th sagittal slice). This holds for sagittal scans converted from DICOM without re-orientation.

### Folder layout (raw data, before pre-processing)

```
raw/
├── healthy/                      # healthy training cohort (no pathology!)
│   ├── images/   case_001.nii.gz, case_002.nii.gz, ...
│   └── uterus/   case_001.nii.gz, case_002.nii.gz, ...      # uterus segmentation
├── calibration/                  # independent healthy cohort, NOT used for training
│   ├── images/   ...
│   └── uterus/   ...
├── test/                         # pathological cohort for evaluation
│   ├── images/   ...
│   ├── uterus/   ...
│   └── lesions/  ...                                        # lesion label maps
└── synthetic/                    # optional: synthetic healthy 2D slices (96 x 96, values in [0, 1])
```

Notes on the folders:
- **`images/`** may also contain one sub-folder per case holding a DICOM series instead of a NIfTI file.
- **`uterus/`:** a uterus segmentation per image, used only to place the crop. Every voxel > 0 counts as uterus. The masks can come from any segmentation model, manual annotation or the dataset itself (e.g. UMD). Without masks, a central crop can be used (`--no_mask`).
- **`lesions/`:** integer label maps with the same size as the image. Default labels:

  | value | lesion | value | lesion |
  |---|---|---|---|
  | 3 | uterine myoma | 7 | adenomyosis |
  | 4 | Nabothian cyst | 8 | ovarian cyst |
  | 5 | endometrial cancer | 9 | Bartholin cyst |
  | 6 | endometriosis | 10 | cervical cancer |

  Values 0, 1 and 2 (background, and uterine wall / cavity in UMD) are not lesions. Edit `evaluation.labels` in `configs/default.yaml` for other labels.
- **Several annotators:** use one sub-folder per annotator instead of `lesions/`, e.g. `test/annotations/reader1/case_001.nii.gz` and `test/annotations/reader2/case_001.nii.gz`.

### Folder layout after pre-processing

Pre-processing writes 96 × 96 × *n* volumes in [0, 1] with unchanged filenames:

```
data/
├── healthy/      images/  uterus/
├── calibration/  images/  uterus/
└── test/         images/  uterus/  lesions/
```

If your data is already cropped to 96 × 96 × *n* and scaled to [0, 1], skip pre-processing and place it directly in this layout. Only `images/` (and `lesions/` for the test set) are needed by the later steps.

**Public evaluation data:** the Uterine Myoma MRI Dataset (UMD, "Large-scale uterine myoma MRI dataset covering all FIGO types", 2024) provides T2w volumes with uterus and myoma / Nabothian-cyst annotations. Use its uterus masks as `uterus/` and its annotations as `lesions/`.

## Workflow: step by step

### Step 1: Pre-processing

```bash
python scripts/preprocess.py --images raw/healthy/images     --uterus_masks raw/healthy/uterus     --out_dir data/healthy
python scripts/preprocess.py --images raw/calibration/images --uterus_masks raw/calibration/uterus --out_dir data/calibration
python scripts/preprocess.py --images raw/test/images        --uterus_masks raw/test/uterus \
                             --lesions raw/test/lesions --out_dir data/test
```

Useful options:
- `--mask_suffix _seg` if masks are named `case_001_seg.nii.gz`.
- `--no_mask` for a central crop without a uterus mask.

### Step 2 (optional): Filter synthetic images

If you generated synthetic slices (e.g. with a DDPM), remove near-copies of real training slices:

```bash
python scripts/filter_synthetic.py --synthetic_dir raw/synthetic --real_dir data/healthy/images \
    --out_dir data/synthetic --max_ssim 0.35
```

### Step 3 (optional): Split a healthy cohort

Only needed if you have **no** separate healthy calibration cohort. This splits one healthy cohort, by patient, into train / calibration / test parts:

```bash
python scripts/make_splits.py --data_dir data/healthy/images --out splits.json --fractions 0.8 0.1 0.1
```

Then add `--splits splits.json` to the training command (uses the `train` part) and to the calibration command (uses the `calibration` part).

### Step 4: Training

```bash
python scripts/train.py --data_dir data/healthy/images --out_dir runs/resvae_seed42 --seed 42
```

- With synthetic data, add `--synthetic_dir data/synthetic`.
- Settings are changed with `--set`, e.g. `--set train.batch_size=16 data.num_workers=2`.
- The healthy volumes are split 80:20 by patient into training and validation. Synthetic slices are added to the training part only.

Output in `runs/resvae_seed42/`:

| File / folder | Content |
|---|---|
| `checkpoints/best.pt` | model with the lowest validation loss; used in the next steps |
| `checkpoints/last.pt` | model after the last epoch |
| `history.csv` | loss terms per epoch |
| `config.yaml` | all settings of this run |
| `split.json` | the files used for training / validation |
| `samples/` | input / reconstruction / residual images of validation slices |

For the seed-sensitivity analysis, repeat training with different seeds (`--seed 1`, `--seed 2`, …) and different `--out_dir`.

### Step 5: Reconstruction

Reconstruct the calibration and test images with the trained model:

```bash
python scripts/reconstruct.py --checkpoint runs/resvae_seed42/checkpoints/best.pt \
    --input_dir data/calibration/images --output_dir results/recon/calibration

python scripts/reconstruct.py --checkpoint runs/resvae_seed42/checkpoints/best.pt \
    --input_dir data/test/images --output_dir results/recon/test --benchmark
```

- Reconstructions keep the input's filename.
- Each reconstructed slice is rescaled to the intensity range of its input slice, as in the paper's evaluation. `--no_rescale` disables this; use the same choice for all cohorts.
- `--benchmark` reports the single-slice reconstruction time (ms/slice, frames/s).

### Step 6: Threshold calibration (healthy data only)

```bash
python scripts/calibrate_threshold.py --images data/calibration/images \
    --recons results/recon/calibration --out results/calibration.json
```

The threshold is the 95th percentile of all anomaly scores of the healthy calibration cohort.

### Step 7: Evaluation

```bash
# one annotation set
python scripts/evaluate.py --images data/test/images --recons results/recon/test \
    --lesions data/test/lesions --calibration results/calibration.json --out_dir results/eval

# several annotators (one sub-folder per annotator) -> inter-observer comparison
python scripts/evaluate.py --images data/test/images --recons results/recon/test \
    --lesions_root data/test/annotations --calibration results/calibration.json --out_dir results/eval

# false positives on additional healthy test data (no lesions)
python scripts/evaluate.py --healthy --images data/healthy_test/images --recons results/recon/healthy_test \
    --calibration results/calibration.json --out_dir results/eval_healthy
```

Output files (one set per annotator):
- `per_slice.csv`
- `per_patient.csv`
- `summary.csv`: one row per lesion type, plus "Overall average" (mean over pathologies). The table is also printed to the terminal.

| Column | Meaning |
|---|---|
| `auc`, `accuracy`, `precision`, `sensitivity`, `specificity` | ROC analysis per slice; metrics at the Youden-optimal threshold; averaged per patient, then across patients |
| `auprc` | Area under the precision-recall curve per patient |
| `dice_patient_*` | Dice per patient at the calibrated threshold (mean, SD, median, IQR) |
| `dice_pooled`, `fpr_pooled` | Dice and false-positive rate over all pixels at the calibrated threshold |
| `best_dice` | Upper-bound Dice at the best global threshold |
| `soft_dice` | Soft Dice of the anomaly map normalised to its slice maximum |

When a slice contains several lesion types, pixels of the other types are excluded while one type is evaluated.

### Step 8: Analyses and figures

```bash
# reconstruction quality healthy vs. pathological (SSIM, PSNR, Mann-Whitney U test)
python scripts/reconstruction_quality.py \
    --group healthy      data/calibration/images results/recon/calibration \
    --group pathological data/test/images        results/recon/test \
    --out results/reconstruction_quality.csv

# figure of one case: annotation | original | reconstruction | residual | overlay | ROC
python scripts/visualize.py --image data/test/images/case_001.nii.gz \
    --recon results/recon/test/case_001.nii.gz --lesion data/test/lesions/case_001.nii.gz \
    --calibration results/calibration.json --out results/figures/case_001.png

# mean ± SD over several training seeds
python scripts/aggregate_runs.py --summaries results/seed1/eval/summary.csv results/seed2/eval/summary.csv \
    --out results/seed_summary.csv
```

### Using the model in Python

```python
import torch
from uadpelvis import load_model, anomaly_map, PostProcConfig
from uadpelvis.data import load_volume

model = load_model("runs/resvae_seed42/checkpoints/best.pt", device="cpu")
vol = load_volume("data/test/images/case_001.nii.gz")  # pre-processed volume (96, 96, n) in [0, 1]
x = torch.from_numpy(vol[:, :, 10])[None, None]     # one slice -> (1, 1, 96, 96)
recon = model.reconstruct(x)
amap = anomaly_map(x[0, 0].numpy(), recon[0, 0].numpy(), PostProcConfig())
```

## Configuration

All settings are in [`configs/default.yaml`](configs/default.yaml). You can change them in two ways:
- copy the file and pass it with `--config my_config.yaml`, or
- override single values with `--set key.subkey=value`.

The most relevant keys:

| Key | Default | Meaning |
|---|---|---|
| `data.patient_regex` | `null` | Regex whose first group is the patient ID in the filename, e.g. `'^(sub-[0-9]+)_'` (`null`: every file is its own patient) |
| `data.val_fraction` | 0.2 | Fraction of patients used for validation |
| `data.synthetic_fraction` | 0.25 | Fraction of the files in `--synthetic_dir` used for training |
| `data.augmentation` | `intensity` | `intensity`, `flip_clahe` or `none` |
| `train.batch_size` | 32 | Batch size |
| `train.max_epochs` / `train.patience` | 500 / 20 | Upper limit of epochs / early-stopping patience |
| `loss.perceptual_weight` | 0.05 | Weight of the RadImageNet term (0 = off, no download needed) |
| `postprocessing.threshold_percentile` | 20 | Per-slice percentile below which residuals are set to 0 |
| `postprocessing.radial_sigma` | 30 | r of the radial weighting (pixels) |
| `postprocessing.use_radial_mask` | true | Disable if the region of interest is not centred in the crop |
| `evaluation.calibration_percentile` | 95 | Percentile of healthy scores used as the threshold |
| `evaluation.labels` | see above | Lesion label values and names |

## Practical notes for your own data

- **Only healthy data for training.** Pathological cases in the training set teach the model to reconstruct pathology. Decide beforehand how to handle borderline findings; for example, isolated Nabothian cysts were considered normal variants in the paper's healthy cohort.
- **Calibration data must be independent** of the training and validation data.
- **Post-processing parameters** (percentile, radius) were chosen on annotated pathological cases in the paper. Treat them as tunable, and re-check them on your data.
- **Other anatomy or contrasts:** the method is not specific to the pelvis. Any 2D slices cropped to 96 × 96 can be used. Adapt the cropping and consider `postprocessing.use_radial_mask=false`.
- **Memory:** all training slices and their augmented copies are kept in RAM. Roughly 5,000 slices of 96 × 96 need about 200 MB.

## Repository structure

```
UADPelvis/
├── LICENSE                       MIT license
├── configs/default.yaml           all settings
├── uadpelvis/                     python package
│   ├── model.py                   ResVAE and checkpoint loading
│   ├── data.py                    NIfTI loading, slice dataset, augmentation, patient-level splits
│   ├── losses.py                  L1/MSE, SSIM, KL with β-annealing, RadImageNet perceptual loss
│   ├── postprocessing.py          anomaly maps, threshold calibration
│   ├── metrics.py                 ROC/Youden, AUPRC, Dice variants, SSIM/PSNR
│   └── utils.py                   configuration, seeding, devices, files
├── scripts/
│   ├── preprocess.py              DICOM/NIfTI → resample → normalise → uterus crop
│   ├── filter_synthetic.py        SSIM filter for synthetic images
│   ├── make_splits.py             patient-level train / calibration / test split
│   ├── train.py                   training with early stopping
│   ├── reconstruct.py             reconstruction + speed benchmark
│   ├── calibrate_threshold.py     fixed threshold from healthy data
│   ├── evaluate.py                evaluation per slice / patient / pathology / annotator
│   ├── reconstruction_quality.py  SSIM/PSNR healthy vs. pathological
│   ├── visualize.py               case figures
│   └── aggregate_runs.py          mean ± SD over training seeds
```

## Training details

The defaults reproduce the training used for the paper:

- **Loss:** L1 reconstruction loss + 0.5 × (1 − SSIM) + β × KL + 0.05 × perceptual loss. The perceptual loss is RadImageNet ResNet-50 layer1/layer2 features, L1 distance, weights 0.3 / 0.15.
- **SSIM term:** computed with scikit-image. It is part of the reported and validation losses, so it affects early stopping, but it does not produce gradients. `--set loss.ssim_backend=torch` makes it differentiable.
- **β schedule:** linear increase from 1e-5 by 9e-7 per epoch (reaching 1e-4 at epoch 100). `--set loss.beta_clamp=true` holds it at 1e-4 after epoch 100.
- **Augmentation (`intensity`):** each training slice receives up to three augmented copies. Each copy independently applies CLAHE with clip limit 0.005 (p = 0.3), CLAHE with clip limit 0.03 (p = 0.1) and log(1 + x) (p = 0.3), and is kept if at least one transform was applied. `flip_clahe` is an alternative: horizontal flip p = 0.9, vertical flip p = 0.7, CLAHE 0.03 p = 0.7.
- **Data split:** 80:20 by patient, seed 42. A random 25 % of the synthetic files is added to the training set only.
- **Optimisation:** AdamW (lr 1e-4, weight decay 0.01), gradient-norm clipping at 1.0, batch size 32.
- **Stopping:** at most 500 epochs, early stopping with patience 20 on the validation loss (training usually stops well before 100 epochs).

## Citation

If you use this code, please cite the paper:

```bibtex
@article{knupfer2026uadpelvis,
  author   = {Knupfer, A. and Müller, J. P. and Verdera, J. A. and Fenske, M. and Mathy, C. S. and Tripathy, S. and Arndt, S. and May, M. S. and Hutter, J.},
  title    = {Unsupervised Anomaly Detection of Diseases in the Female Pelvis for Real-Time MR Imaging},
  journal  = {Magnetic Resonance in Medicine},
  keywords = {abdominal MRI, pelvic disorders, unsupervised anomaly detection, women's health},
  doi      = {10.1002/mrm.70698},
  url      = {https://onlinelibrary.wiley.com/doi/abs/10.1002/mrm.70698},
  eprint   = {https://onlinelibrary.wiley.com/doi/pdf/10.1002/mrm.70698}
}
```

Please also cite the resources this work builds on where relevant:
- **RadImageNet** (pre-trained weights for the perceptual loss): *Radiology: Artificial Intelligence*, 2022.
- **UMD** (public uterine myoma MRI dataset used for evaluation), 2024.
- **DDPM uterine MRI synthesis** (synthetic healthy training slices): [arXiv:2508.07903](https://arxiv.org/abs/2508.07903).

## License

The code is released under the [MIT License](LICENSE). Pre-trained RadImageNet weights and the UMD dataset are not part of this repository; they are downloaded separately and fall under their own licenses.

## Acknowledgements

Funding and acknowledgements are listed in the paper. Questions and bug reports: please open an issue in this repository.
