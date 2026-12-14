# MedCare — Project Overview

> Academic research prototype for multimodal skin lesion classification on PAD-UFES-20.  
> Not a medical device. Not for clinical use.

---

## What the Project Does

MedCare trains and serves a multimodal neural network that classifies dermoscopic skin lesion images into one of six diagnostic categories, using both the image and 19 structured clinical fields as inputs. The system is wrapped in a three-page React web application backed by a FastAPI REST API.

## The Dataset: PAD-UFES-20

| Item | Value |
|---|---|
| Source | Federal University of Espírito Santo (Brazil) |
| Reference | Pacheco et al., 2020. DOI: 10.1016/j.compbiomed.2020.103765 |
| Records | 2,298 lesion images |
| Patients | 1,373 (up to 10 lesions per patient) |
| Classes | 6 (ACK, BCC, MEL, NEV, SEK, SCC) |
| Metadata columns | 26 (19 used as model inputs) |
| Images | 2,298 PNG files, all resolved on disk |
| Imbalance | BCC 845 vs. MEL 52 (ratio 16.25×) |

## The Six Diagnostic Classes

| Code | Full Name | Clinical Group |
|---|---|---|
| ACK | Actinic Keratosis | Pre-cancerous |
| BCC | Basal Cell Carcinoma | Malignant skin cancer |
| MEL | Melanoma | Malignant skin cancer (most dangerous) |
| NEV | Nevus (mole) | Benign |
| SEK | Seborrheic Keratosis | Benign |
| SCC | Squamous Cell Carcinoma (incl. Bowen's disease) | Malignant skin cancer |

## The Three Application Pages

### Page 1 — Lesion Prediction
Upload a dermoscopic photo + fill in the patient's clinical information. The multimodal fusion model returns a probability distribution, a certainty label, and an exact decomposition of how much the image vs. clinical data drove each class score. The 10 most similar training images are retrieved by cosine similarity of the image embedding.

### Page 2 — Dataset Analytics
Full interactive profiling of the PAD-UFES-20 dataset: class distribution, demographic variables, missing-value analysis, data quality indicators, and patient-level split details. All numbers are read directly from `metadata.csv` and the frozen split manifest — nothing is simulated. A floating RAG chat assistant can answer questions about the dataset in French.

### Page 3 — Technical Report
Complete transparent account of the multi-phase improvement study: 50 experiments tracked, 17 training techniques described, hyperparameter tables, performance charts with error bars, 9-phase engineering history, confusion matrices, and a PDF export button. A second RAG chat can compare the reference article with the project's own results.

## Key Design Principles

1. **No test-set leakage**: the web application never loads or evaluates the test split. This is enforced structurally and verified by the test suite.
2. **Patient-level split**: all lesions from a patient are assigned to exactly one partition.
3. **Hash verification**: all 4 model artifacts are SHA-256 verified at startup; the backend refuses predictions on any mismatch.
4. **Honest uncertainty**: validation metrics are displayed with a prominent note that they are optimistic (the validation set also guided modelling decisions).
5. **Graceful degradation**: all LLM features (chat, narration) fall back to deterministic template text when Ollama is unavailable.

## What This Project Is Not

- It is **not a medical device**
- It has **not been clinically validated**
- Predictions must **never** be used for clinical diagnosis or treatment decisions
- It is a **research prototype** to demonstrate multimodal ML fusion on a small, imbalanced medical dataset

## Project Evolution (9 Phases)

| Phase | Description |
|---|---|
| Initial project | `src/train.py` trains 7 experiments (image, tabular RF, text TF-IDF, 4 fusions); results in `results/` |
| Diagnosis | No label leakage found; "text" modality is just clinical fields rewritten as sentences |
| Phase 1 | Dataset audit: missing-value blocks, duplicate images, feature inventory |
| Phase 2 | Image checkpoint evaluation: strong overfitting detected (train F1 0.95, val F1 0.50) |
| Phase 3 | 30-run preprocessing sensitivity study; first matrix invalidated due to column-order bug; corrected and rerun |
| Phase 4 tabular | 50 runs: class weighting, focal loss, oversampling — no variant meets the pre-registered improvement criterion |
| Phase 4 image (D0-REPRO) | Original recipe rerun 3 seeds: macro-F1 0.461 ± 0.032, worse than existing checkpoint |
| Phase 4 fusion | New fusion head trained 5 seeds on frozen encoders: macro-F1 0.604 ± 0.005 |
| Application | `app_phase4_fusion.py` routes the unchanged pipeline through the new fusion head; web app uses seed 42 |
