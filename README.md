## Abstract

**Purpose:** To establish a framework for anomaly detection in pelvic MRI that generalizes across heterogeneous acquisition protocols and enables real-time–compatible identification of pathological regions without restriction to predefined disease labels.

**Methods:** 294 data sets ($2{,}820$ slices) of exclusively healthy sagittal T2-weighted pelvic scans acquired across a wide range of imaging protocols were augmented with synthetically generated data. A residual variational autoencoder was trained. During inference, reconstruction error heatmaps highlight deviations from learned healthy anatomy. Model performance was evaluated quantitatively on the publicly available Uterine Myoma MRI Dataset and through inter-observer clinical assessment across endometrial cancer, endometriosis, and adenomyosis cases.

**Results:** The framework achieved an AUC of $0.736$, sensitivity of $0.838$, and specificity of $0.692$ on the UMD dataset at a reconstruction speed of $92.6$ frames per second. A statistically significant reconstruction quality gap between healthy and pathological cases ($\Delta\mathrm{SSIM} = 0.30$, $p <$ $.001$) confirmed the differential reconstruction error as the core detection signal. Inter-observer evaluation revealed moderate overall annotation agreement (ICC $= 0.587$, 95\,\% CI $[0.37, 0.76]$), with substantially higher consistency for focal than for diffuse pathologies, highlighting the impact of annotation variability on performance assessment.

**Conclusions:** The proposed framework establishes a baseline for real-time anomaly detection in the female pelvis, supporting future clinical integration without disease-specific training. Prospective datasets are available for academic collaboration.

---
