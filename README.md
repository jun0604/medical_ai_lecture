# Healthy-to-Stroke Transfer for FES Timing Prediction

An offline feasibility study of healthy-to-stroke transfer for functional electrical stimulation (FES) timing prediction using surface electromyography (sEMG) and heel kinematics.

## Overview

This project investigates whether models trained on healthy individuals can identify a pre-event gait interval in stroke survivors without updating classifier weights on patient data. The reference event is the maximum ankle dorsiflexion angle during stance (denoted HR in the code). Patient-specific threshold calibration is performed using the first walking recording, and subsequent recordings are reserved for testing.

The main reported experiment compares seven classifiers: LDA, Logistic Regression, RBF-SVM, LightGBM, TabM, TabPack, and EDL-MLP. The code also supports RealMLP-TD-S, which is omitted from the main seven-model comparison because its saved CUDA artifact failed CPU benchmarking. The primary outcome is the on-time trigger rate. Window-level classification, trigger timing, and single-window CPU inference latency are also evaluated.

## Repository Structure

```text
.
├── .vscode/
│   └── launch.json
├── data/
│   ├── 50_StrokePiG/
│   │   ├── TVC03/
│   │   ├── ...
│   │   └── TVC60/
│   └── 138_Healthy/
│       └── 138_HealthyPiG_10.05/
│           ├── SUBJ01/
│           ├── ...
│           └── SUBJ138/
├── preprocessing_healthy.py
├── preprocessing_stroke.py
├── feature_extraction_healthy.py
├── feature_extraction_stroke.py
├── training_healthy.py
├── evaluation_stroke.py
├── requirement.txt
└── README.md
```

Place the original C3D recordings inside their respective subject directories. The ellipses indicate intervening subject folders, not literal directory names; patient IDs need not be consecutive. The dataset directories are not included in the supplied code archive. The healthy source dataset contains 138 subject directories as specified by the dataset layout; the analysis uses the 60 subjects satisfying the configured eligibility criteria. The stroke analysis targets 50 patients. Actual eligible counts are checked by the scripts rather than assumed from folder names.

## Processing Pipeline

```mermaid
flowchart TD
    H[Healthy C3D recordings] --> HP[Healthy preprocessing]
    HP --> HF[24-feature extraction and LOSO feature fitting]
    HF --> HT[Healthy LOSO and full-cohort training]
    S[Stroke C3D recordings] --> SP[Patient-wise preprocessing]
    HT --> SP
    SP --> SF[24-feature extraction with frozen healthy parameters]
    HT --> SF
    SF --> EV[Frozen classifier evaluation]
    HT --> EV
    EV --> C[Session 1 threshold calibration]
    C --> T[Session 2+ test evaluation]
    EV --> L[Single-window CPU latency]
```

### Preprocessing

| Setting | Value |
|---|---|
| sEMG channels | Tibialis anterior (TA), gastrocnemius (GAS) |
| Kinematics | Ipsilateral heel-marker Z coordinate |
| EMG filter | Fourth-order causal Butterworth bandpass, 20–450 Hz (upper cutoff adjusted to sampling rate) |
| Heel Z smoothing | Causal trailing moving average, 50 ms |
| Window length / step | 100 ms / 10 ms |
| Reference event (HR) | Peak ankle dorsiflexion during stance |
| Minimum contralateral foot-off to HR interval | 300 ms |
| Stroke normalization | Session 1 EMG DC and RMS parameters, frozen for subsequent sessions |

Decision timestamps are aligned to the reference event for offline analysis. Windows must not begin before contralateral foot-off; only leading negative windows may be absent.

| Region | HR-relative decision time | Label |
|---|---|---|
| Early | [-300, -200) ms | 0 |
| On-time | [-200, -100) ms | 1 |
| Late | [-100, 0) ms | -1 (excluded from binary classification; retained for trigger evaluation) |

### Feature Extraction

| Branch | Features | Count |
|---|---|---:|
| TA | RMS_TA, WL_TA, RMS_Slope_TA | 3 |
| GAS | RMS_GAS, WL_GAS, RMS_Slope_GAS | 3 |
| Coordination | CoactivationDifference_TA_GAS | 1 |
| Z | Velocity_Slope, CurrentHeight, CurrentJerk, CurrentAcceleration | 4 |
| NKPR | NKPR, Absolute_NKPR, NKPR_Slope | 3 |
| PPTS | PPTS_Early, PPTS_Approaching, PPTS_TargetA, PPTS_TargetB, PPTS_TargetDistance_Slope | 5 |
| NST | NST_Magnitude, NST_Angle, NST_Speed, NST_AngularVelocity, NST_Curvature | 5 |
| **Total** | | **24** |

Population-dependent feature parameters are estimated from healthy training subjects only, with subject-wise cross-fitting for training features and frozen parameters for held-out subjects and stroke patients.

### Training and Evaluation

- Healthy cohort: leave-one-subject-out (LOSO) validation, followed by final training on all 60 eligible healthy subjects.
- Frozen transformations: median imputation, standardization, and PCA fitted on healthy training data.
- Stroke cohort: Session 1 for EMG normalization and threshold calibration; Session 2 onward for independent testing within each patient. No patient-specific classifier fitting.
- Direct condition: source probability threshold (default 0.5).
- Calibrated condition: maximize Session 1 on-time trigger rate; ties favor fewer early triggers, then proximity to the source threshold, then a higher threshold.
- Trigger rule: the first region containing six threshold crossings triggers at its sixth crossing; crossings need not be consecutive and counts reset at region boundaries.
- CPU benchmark: batch size 1, one thread requested, 100 warm-up calls and 1,000 measured calls per model on patient-balanced test windows. Only `predict_proba()` is timed.

## Installation

Python 3.11 is recommended. The current training script requires CUDA for its final reload check. Create an environment and install the dependencies recorded in `requirement.txt`. The file includes a Python version entry, which is not a pip package; omit it when installing with pip.

```bash
conda create -n fes-timing python=3.11 -y
conda activate fes-timing
python -c "from pathlib import Path; Path('requirements-pip.txt').write_text('\n'.join(x for x in Path('requirement.txt').read_text().splitlines() if x.strip() and not x.lower().startswith('python=='))+'\n')"
python -m pip install -r requirements-pip.txt
```

Install a CUDA-compatible PyTorch build for training (see https://pytorch.org/get-started/locally/). PyTorch is required by the neural classifiers but is not pinned in the supplied dependency file. Ensure `joblib` is installed (it is imported directly and may be installed as a scikit-learn dependency). Use a compatible package environment for loading saved models; only load trusted artifacts. The availability of the listed package versions has not been verified here.

## Running the Current Code

Run commands from the repository root. The archived `.vscode/launch.json` contains older Z-only settings; update its training and evaluation entries to match the commands below.

**Code version:** replace the archived `training_healthy.py` and `evaluation_stroke.py` with the newly supplied `training_healthy(1).py` and `evaluation_stroke(2).py`, respectively (rename them to remove the upload suffixes). Both now support the full 24-feature experiment. The evaluator imports `training_healthy` directly. The commands below explicitly select PCA16 and the seven benchmarked models; the training script otherwise defaults to no PCA and all eight supported models.

**Hardware:** the current training script explicitly reloads final models with `device='cuda'`, so a CUDA-capable PyTorch environment is required for the documented training workflow. Its training-stage latency output is not guaranteed to be CPU-only; use the separate stroke CPU benchmark for reporting.

### 1. Healthy preprocessing

```bash
python preprocessing_healthy.py --root data/138_Healthy/138_HealthyPiG_10.05 --out healthy_preprocessed_pooled100_cfo300_z50 --expected-subjects 60 --z-smoothing-ms 50
```

### 2. Healthy feature extraction

```bash
python feature_extraction_healthy.py --root healthy_preprocessed_pooled100_cfo300_z50 --out healthy_features_full24_z50 --mode both --expected-subjects 60 --crossfit-folds 60 --seed 42
```

### 3. Healthy LOSO and full-cohort training (Full24–PCA16)

```bash
python training_healthy.py --root healthy_features_full24_z50 --out healthy_final_models_z50_pca16 --pca-components 16 --expected-subjects 60 --device cuda --models LDA LogisticRegression RBF-SVM LightGBM TabM EDL-MLP TabPack
```

The training script fits median imputation, standardization and PCA within each LOSO training fold, then refits on all 60 healthy subjects. TabPack uses a subject-disjoint inner split with population-feature recomputation for model selection before refitting on the outer training subjects. The final bundle contains the fitted transforms and model manifest. The default TabM epoch candidate is 100; keep a fixed candidate for an unbiased outer-fold assessment.

### 4. Stroke preprocessing and feature extraction

```bash
python preprocessing_stroke.py --root data/50_StrokePiG --healthy-root healthy_final_models_z50_pca16 --out stroke_preprocessed_patientwise100_cfo300_z50 --expected-healthy-subjects 60
python feature_extraction_stroke.py --root stroke_preprocessed_patientwise100_cfo300_z50 --healthy-root healthy_final_models_z50_pca16 --out stroke_features_patientwise24_z50 --expected-healthy-subjects 60
```

Use the same completed healthy bundle throughout. Stroke feature extraction copies source metadata and records hashes; the evaluator checks exact agreement. If changing the healthy model bundle, regenerate the stroke feature output and, if required by source validation, preprocessing metadata in separate output directories. Do not mix PCA16, no-PCA or Z-only artifacts.

### 5. Stroke evaluation (Full24–PCA16)

```bash
python evaluation_stroke.py --root stroke_features_patientwise24_z50 --healthy-root healthy_final_models_z50_pca16 --out stroke_evaluation_transfer_ontime_regional_z50_pca16_7models --device cpu --min-windows 6 --expected-healthy-subjects 60 --models LDA LogisticRegression RBF-SVM LightGBM TabM EDL-MLP TabPack
```

The evaluation also launches an isolated CPU latency benchmark in the output directory's `cpu_latency/` subfolder. For latency only:

```bash
python evaluation_stroke.py --root stroke_features_patientwise24_z50 --healthy-root healthy_final_models_z50_pca16 --out stroke_cpu_latency_z50_pca16_7models --device cpu --expected-healthy-subjects 60 --latency-warmup 100 --latency-repeats 1000 --latency-only --models LDA LogisticRegression RBF-SVM LightGBM TabM EDL-MLP TabPack
```

Use new or empty output directories for each run. Update all `--healthy-root` values in the archived launch configuration to `healthy_final_models_z50_pca16` and the training argument `--pca-components` to `16`.

## Main Experimental Results (Full24–PCA16)

The following results are from the previously reported main experiment, from the existing Full24–PCA16 result CSVs; no new training was performed for this README. Healthy LOSO uses 60 subjects; stroke evaluation uses 50 patients. Values are subject-level means, except CPU latency, which is the mean single-window prediction time.

| Model | Healthy BAcc (%) | Stroke BAcc (%) | Stroke F1 (%) | Stroke AUC (%) | Direct On-time (%) | Calibrated On-time (%) | CPU latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LDA | 73.18 | 59.59 | 58.87 | 62.65 | 22.00 | 34.85 | 0.075 |
| Logistic Regression | 73.39 | 60.35 | 59.41 | 63.72 | 22.96 | 35.01 | 0.072 |
| RBF-SVM | 80.27 | 71.88 | 71.86 | 78.51 | 51.48 | 60.27 | 0.291 |
| LightGBM | 80.94 | 74.83 | 74.24 | 82.08 | 39.27 | 72.67 | 0.336 |
| TabM | 84.01 | 77.71 | 77.75 | 85.37 | 44.43 | 77.86 | 0.111 |
| EDL-MLP | 83.85 | 77.88 | 79.03 | 85.21 | 68.61 | 79.67 | 0.129 |
| TabPack | 83.94 | 78.79 | 79.36 | 85.69 | 70.72 | 83.26 | 0.217 |

TabPack achieved an on-time trigger rate of 83.26 ± 19.32%, an early rate of 4.07%, a late rate of 10.15%, and a missed rate of 2.53% after patient-specific threshold calibration. The reported mean CPU inference latency was 0.217 ± 0.057 ms. RealMLP-TD-S was evaluated separately but excluded from this seven-model comparison because CPU benchmarking was unsuccessful due to CUDA artifact compatibility.

## Output Files

| Stage | Representative outputs |
|---|---|
| Preprocessing | `config.json`, `subject_qc.csv`, window NPZ/CSV pairs |
| Healthy features | `base_features.csv`, `folds/`, `full/`, `feature_config.json` |
| Healthy training | `validation_summary.csv`, `models/`, `model_manifest.json`, `transform_parameters.json` |
| Stroke features | `<patient>/calibration_features.csv`, `<patient>/test_features.csv`, `source_manifest.json` |
| Stroke evaluation | `test_summary.csv`, `test_patient_metrics.csv`, `test_session_metrics.csv`, `thresholds.csv`, `stance_trigger_predictions.csv`, `paired_threshold_comparison.csv` |
| CPU benchmark | `inference_latency_cpu.csv`, `inference_latency_cpu_raw.csv`, `latency_sample_manifest.csv`, `latency_settings.json` |

## Additional Experiments

- Planned feature ablation: Z-only PCA4 versus the full neuromuscular–kinematic feature set. This requires the separate Z-only training/evaluation implementation; it is not a mode of the newly supplied Full24 scripts.
- Planned PCA dimensionality comparison: 8, 12, 16, and no PCA (24 features), using the Full24 training implementation.
- Planned comparison of threshold calibration objectives and cross-domain SHAP analysis in a common frozen PCA space.

## Scope and Limitations

This is an HR-aligned offline feasibility study, not a prospective real-time FES controller or a clinical intervention study. The reference event is an operational peak-dorsiflexion definition, not independently verified heel rise. The region-specific trigger rule uses reference-event alignment; its performance cannot be assumed to transfer directly to continuous online operation. CPU latency excludes signal preprocessing, feature computation, PCA transformation, communication and stimulation delays. Clinical effectiveness and online deployment remain future work.

## Data Availability and Responsible Use

Obtain the healthy and stroke C3D datasets from their original providers under the applicable terms of use. Do not upload patient recordings, subject-level outputs, or model artifacts without appropriate authorization. Keep generated data and `__pycache__/` out of version control. This repository is intended for research use.
