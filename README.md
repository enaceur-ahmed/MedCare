# MedCare — Multimodal Skin Lesion Diagnosis

<div align="center">

![MedCare](https://img.shields.io/badge/MedCare-Skin%20Lesion%20AI-356b48?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0xMiAyQzYuNDggMiAyIDYuNDggMiAxMnM0LjQ4IDEwIDEwIDEwIDEwLTQuNDggMTAtMTBTMTcuNTIgMiAxMiAyek0xMSAxN3YtNkg5bDMtNCAzIDR6Ii8+PC9zdmc+)
[![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18.3-61DAFB?style=flat-square&logo=react&logoColor=black)](https://react.dev)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Vite](https://img.shields.io/badge/Vite-5.4-646CFF?style=flat-square&logo=vite&logoColor=white)](https://vitejs.dev)
[![License](https://img.shields.io/badge/License-Academic%20Research-lightgrey?style=flat-square)](#license)

**A multimodal machine-learning research prototype for dermoscopic skin lesion classification.**  
Combines lesion images, structured clinical metadata, and learned embeddings through a late-fusion neural architecture
trained on the [PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1) dataset.

[Live Demo](#installation-guide) · [API Docs](#api-documentation) · [Architecture](#system-architecture) · [Results](#model-performance)

> ⚠️ **Academic research prototype only. Not a medical device. Predictions must never be used for clinical decisions.**

</div>

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Database Architecture](#dataset-architecture)
- [Application Workflows](#application-workflows)
- [Project Structure](#project-structure)
- [Installation Guide](#installation-guide)
- [Configuration](#configuration)
- [Usage Guide](#usage-guide)
- [API Documentation](#api-documentation)
- [Model Performance](#model-performance)
- [Testing](#testing)
- [Deployment](#deployment)
- [Security Considerations](#security-considerations)
- [Future Improvements](#future-improvements)
- [Author](#author)
- [License](#license)

---

## 🏥 Project Overview

**MedCare** is a full-stack AI research system for dermoscopic skin lesion analysis built on the **PAD-UFES-20** dataset — 2,298 lesion images from 1,373 patients collected at the Federal University of Espírito Santo (Brazil).

### The Problem

Skin cancer is one of the most common cancers worldwide. Early and accurate classification of skin lesions is critical, yet challenging even for experienced clinicians. Dermoscopic images combined with patient clinical history provide complementary diagnostic signals that neither alone fully captures.

### Objectives

- Demonstrate that **multimodal fusion** (image + clinical metadata) outperforms single-modality models
- Provide a **reproducible, transparent** experimental pipeline with strict patient-level data splits
- Build a **web interface** that exposes predictions, modality contribution analysis, similar case retrieval, and full technical reporting
- Maintain **complete honesty** about limitations: no fabricated results, no test-set leakage, no clinical claims

### Target Users

- Medical AI researchers studying multimodal fusion approaches
- Dermatology researchers exploring computer-aided diagnosis
- ML engineers learning reproducible experimental design on medical imaging datasets

---

## ✨ Key Features

### 🔬 Page 1 — Lesion Prediction
- **Multimodal fusion prediction**: upload a lesion photo + fill 19 clinical fields → probability distribution across 6 diagnostic classes
- **Confidence assessment**: three-level certainty label (clear / moderate / uncertain) with margin analysis
- **Exact modality decomposition**: the linear fusion head is decomposed algebraically — the contribution of the image embedding vs. the clinical embedding to each logit is computed exactly (not estimated)
- **Single-modality comparisons**: parallel predictions from the image-only and clinical-only branches shown alongside the fusion result
- **Missing-value transparency**: fields left as "unknown" are imputed using training-split statistics; every imputed field is listed in the response
- **Similar cases panel**: retrieves the 10 nearest training images by cosine similarity of the 576-D image embedding, with optional LLM-narrated summary (Llama 3.2 1B via Ollama)

### 📊 Page 2 — Dataset Analytics
- **Full dataset profiling**: 2,298 records, 1,373 patients, 26 columns, 6 diagnostic classes
- **Class imbalance visualization**: BCC (36.8 %) vs. MEL (2.3 %), ratio 16.25×
- **Patient-level split display**: 758 / 787 / 753 (train / val / test), zero patient overlap verified
- **Missing-value analysis**: 804-row missing block identified and characterized
- **Column-level metadata**: role, type, completeness for every column from the Phase 1 audit
- **RAG chat assistant**: ask questions about the dataset in French; answered by TF-IDF retrieval + local Llama 3.2 1B with automatic fact-checking

### 📄 Page 3 — Technical Report
- **Full experiment inventory**: 50 experiments/models tracked — existing, new (Phase 4), variants, designed-but-unexecuted, invalidated
- **Technique catalogue**: 17 training techniques with executed/designed/reviewed status
- **Hyperparameter tables**: exact optimizer, lr, batch, epochs, dropout for every training run
- **Performance comparison charts**: accuracy, macro-F1, balanced accuracy with ± 1 SD error bars across 5 seeds
- **Confusion matrices**: selectable per model from saved `predictions_val.csv`
- **Decision history**: 9-phase engineering timeline with facts and interpretations separated
- **PDF export**: full report printable from the browser
- **RAG comparator chat**: compare the reference article with project results using dual-source retrieval

### 🛡️ Research Integrity Features
- **SHA-256 hash verification** of all 4 model artifacts at startup; refuses to serve predictions if any hash mismatches
- **Test split never loaded** by the web application or analytics backend (enforced in code and verified by tests)
- **Patient-level split** prevents any patient appearing in more than one partition
- **Validation note** displayed prominently: validation metrics are optimistic (the validation set also guided modelling decisions)

---

## 🛠️ Technology Stack

### Frontend
| Technology | Version | Purpose |
|---|---|---|
| React | 18.3.1 | UI framework |
| Vite | 5.4.11 | Build tool & dev server |
| Recharts | 2.13.3 | Charts (histograms, bar, confusion matrix) |
| Lucide React | 0.460.0 | Icon set |
| CSS Custom Properties | — | Green medical design system |

### Backend
| Technology | Version | Purpose |
|---|---|---|
| FastAPI | 0.110+ | REST API framework |
| Uvicorn | 0.29+ | ASGI server |
| Pydantic v2 | 2+ | Request/response validation |
| pypdf | 4+ | Article PDF extraction (Report Chat) |
| python-multipart | 0.0.9+ | File upload handling |

### Machine Learning
| Technology | Version | Purpose |
|---|---|---|
| PyTorch | 2.9.1+cpu | Image branch + neural encoders + fusion head |
| torchvision | 0.24.1+cpu | MobileNetV3-Small (ImageNet weights) |
| scikit-learn | 1.8.0 | Preprocessing, RandomForest, TF-IDF, LogReg |
| pandas | 3.0.2 | Metadata loading and analysis |
| NumPy | 2.5.4 | Numerical computation |
| Pillow | 13.0.0 | Image loading and preprocessing |

### Optional / Integrations
| Technology | Purpose |
|---|---|
| Ollama (llama3.2:1b) | Local LLM for chat narration (graceful degradation if absent) |
| Streamlit 1.68.0 | Original prototype UI (`streamlit_app.py`) |

### Infrastructure
| Item | Detail |
|---|---|
| Python | 3.14.2 |
| Node.js | 22.x |
| Hardware tested | AMD Ryzen 5 3550H, CPU-only (CUDA auto-detected if available) |

---

## 🏗️ System Architecture

```mermaid
graph TB
    subgraph Client["Browser Client"]
        UI["React 18 SPA · Vite · port 5173"]
    end

    subgraph Backend["FastAPI Backend · port 8000"]
        API["REST API · backend/main.py"]
        INF["Inference Engine"]
        ANA["Dataset Analytics"]
        SC["Similar Cases"]
        TR["Technical Report"]
        CHAT["RAG Chat (Dataset + Report)"]
    end

    subgraph ML["ML Models (all verified by SHA-256)"]
        IMG["MobileNetV3-Small\n576-D image embedding"]
        TAB["TabularEncoder MLP\n33→32→64-D embedding"]
        FUS["Fusion Head\nDropout(0.25)+Linear(640,6)\nPhase 4 · seed 42"]
        PREP["Preprocessor\nMedian+StdScaler+OneHot"]
    end

    subgraph Data["Dataset & Artifacts"]
        META["metadata.csv\n2,298 records · 1,373 patients"]
        IMGS["images/ · 2,298 PNG files"]
        RESULTS["Saved experiment results\n50 models tracked"]
    end

    subgraph LLM["Optional Local LLM"]
        OLLAMA["Ollama · llama3.2:1b\n127.0.0.1:11434"]
    end

    UI -->|"HTTP /api/*"| API
    API --> INF & ANA & SC & TR & CHAT
    INF --> IMG & TAB & PREP & FUS
    SC --> IMG & IMGS
    ANA --> META & RESULTS
    TR --> RESULTS
    CHAT -.->|"optional"| OLLAMA
    SC -.->|"optional narration"| OLLAMA
```

### Component Responsibilities

| Component | File | Responsibility |
|---|---|---|
| `main.py` | `backend/main.py` | FastAPI app, CORS, lifespan (hash verification at startup), static serving |
| `inference.py` | `backend/inference.py` | FusionPredictor class: hash verification, image tensor prep, tabular feature build, forward pass, modality decomposition |
| `dataset_analytics.py` | `backend/dataset_analytics.py` | All dataset statistics read from `metadata.csv` and frozen split manifest |
| `similar_cases.py` | `backend/similar_cases.py` | FAISS-free cosine similarity search over 576-D training embeddings; LLM narration with 7-point auto-check |
| `dataset_chat.py` | `backend/dataset_chat.py` | TF-IDF RAG over 50+ French fact sheets; answer verification (numbers, class codes, language) |
| `report_chat.py` | `backend/report_chat.py` | Dual-source RAG (article PDF + project results); per-source number attribution check |
| `technical_report.py` | `backend/technical_report.py` | Builds full 50-experiment inventory from saved result files; never re-trains or loads test data |

---

## 🗄️ Dataset Architecture

### PAD-UFES-20 Structure

```mermaid
erDiagram
    PATIENT {
        string patient_id PK
        int age
        string gender
        int fitspatrick
        string background_father
        string background_mother
    }

    LESION {
        string lesion_id PK
        string patient_id FK
        float diameter_1
        float diameter_2
        string region
        bool smoke
        bool drink
        bool pesticide
        bool has_piped_water
        bool has_sewage_system
        bool skin_cancer_history
        bool cancer_history
        bool itch
        bool grew
        bool hurt
        bool changed
        bool bleed
        bool elevation
        bool biopsed
    }

    IMAGE {
        string img_id PK
        string lesion_id FK
        string diagnostic
        string file_path
    }

    SPLIT {
        string img_id FK
        string partition
    }

    PATIENT ||--o{ LESION : "1 patient → up to 10 lesions"
    LESION ||--o{ IMAGE : "1 lesion → 1 image"
    IMAGE ||--|| SPLIT : "assigned to train/val/test"
```

### Dataset Statistics (verified from running API)

| Metric | Value |
|---|---|
| Total records | 2,298 |
| Unique patients | 1,373 |
| Unique lesions | 2,298 |
| Diagnostic classes | 6 (ACK, BCC, MEL, NEV, SEK, SCC) |
| Images resolved on disk | 2,298 / 2,298 |
| Clinical columns (model inputs) | 19 |
| Total columns | 26 |
| Dataset completeness | 82.5 % |
| Missing-value block | 804 rows (35.0 %) — same 7 columns absent together |
| Byte-identical image groups | 15 (none cross the split boundary) |

### Class Distribution

| Code | Diagnosis | Count | % | Group |
|---|---|---|---|---|
| **BCC** | Basal Cell Carcinoma | 845 | 36.77 % | Malignant |
| **ACK** | Actinic Keratosis | 730 | 31.77 % | Pre-cancerous |
| **NEV** | Nevus (mole) | 244 | 10.62 % | Benign |
| **SEK** | Seborrheic Keratosis | 235 | 10.23 % | Benign |
| **SCC** | Squamous Cell Carcinoma | 192 | 8.36 % | Malignant |
| **MEL** | Melanoma | 52 | 2.26 % | Malignant |
| | **Imbalance ratio (BCC/MEL)** | | **16.25×** | |

### Patient-Level Split

| Partition | Records | Patients | Purpose |
|---|---|---|---|
| Train | 758 | 458 | Encoder & fusion training |
| Validation | 787 | 458 | Model selection (Phase 3 & 4) |
| Test | 753 | 457 | Final evaluation (never used by web app) |

Split method: `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` stratified by patient primary diagnosis. Zero patient overlap verified.

---

## 🔄 Application Workflows

### Prediction Workflow

```mermaid
sequenceDiagram
    actor User
    participant UI as React Frontend
    participant API as FastAPI :8000
    participant INF as Inference Engine
    participant ML as Model Layer

    User->>UI: Upload lesion photo (PNG/JPEG)
    User->>UI: Fill 19 clinical fields
    User->>UI: Click "Analyser la lésion"
    UI->>API: POST /api/predict\n(multipart: image + JSON metadata)
    API->>INF: validate inputs
    INF->>INF: Validate image format/size
    INF->>INF: Build clinical record,\nimpute missing values
    INF->>ML: image_tensor_from_pil(image)
    ML-->>INF: 576-D image embedding
    INF->>ML: tabular_features(record, preprocessor)
    ML-->>INF: 64-D tabular embedding
    INF->>ML: fusion_head([576 || 64])
    ML-->>INF: 6-class probabilities
    INF->>INF: Decompose logits:\nimage_part + tabular_part + bias
    INF->>INF: Compute certainty label
    INF-->>API: Prediction result + decomposition
    API-->>UI: JSON response
    UI->>UI: Render confidence ring,\nprobability chart,\nmodality analysis
    UI->>API: POST /api/similar-cases
    API-->>UI: Top-10 training images
    UI->>User: Display full results
```

### Similar Cases Retrieval (index must be pre-built)

```mermaid
flowchart LR
    BUILD["python -B -m backend.similar_cases --build\nOne-time offline step"]
    BUILD --> IDX["backend/artifacts/\nsimilar_cases_index.npz\nsimilar_cases_index.json\nsimilar_cases_validation.json"]

    UPLOAD["User uploads image"]
    UPLOAD --> EMBED["Embed via image branch\n576-D L2-normalised vector"]
    EMBED --> COS["Cosine similarity\nvs 758 training vectors"]
    COS --> TOP10["Top 10 neighbours\n+ class counts + similarity scores"]
    TOP10 --> OPT{"Ollama\navailable?"}
    OPT -->|"yes"| LLM["llama3.2:1b generates\nFrench paragraph\n→ 7-point auto-check"]
    OPT -->|"no"| TMPL["Deterministic template text"]
    LLM & TMPL --> RESP["Response to frontend"]
```

---

## 📁 Project Structure

```
projet2000/                          # Project root (MedCare)
├── README.md                        # This file
├── requirements.txt                 # Root Python dependencies (ML stack)
├── metadata.csv                     # PAD-UFES-20 dataset (2,298 records)
├── streamlit_app.py                 # Original Streamlit prototype UI
│
├── backend/                         # FastAPI REST API
│   ├── main.py                      # App entrypoint, all routes, lifespan
│   ├── inference.py                 # FusionPredictor: hash-verified inference
│   ├── dataset_analytics.py         # Dataset statistics endpoints
│   ├── similar_cases.py             # Cosine-similarity case retrieval + LLM
│   ├── dataset_chat.py              # RAG chat over dataset fact sheets
│   ├── report_chat.py               # RAG chat comparing article vs project
│   ├── technical_report.py          # Full experiment inventory builder
│   ├── schemas.py                   # Pydantic response models
│   ├── requirements.txt             # Backend-specific dependencies
│   ├── artifacts/                   # Pre-built similar-cases index
│   │   ├── similar_cases_index.npz
│   │   ├── similar_cases_index.json
│   │   └── similar_cases_validation.json
│   └── tests/                       # Backend test suite
│       ├── test_api.py              # Startup, parity, validation, analytics
│       ├── test_dataset_chat.py
│       ├── test_report_chat.py
│       └── test_similar_cases.py
│
├── frontend/                        # React + Vite SPA
│   ├── package.json
│   ├── vite.config.js               # Proxy /api → :8000
│   ├── index.html
│   └── src/
│       ├── App.jsx                  # Root: sidebar, navigation, health status
│       ├── main.jsx                 # React DOM entry point
│       ├── pages/
│       │   ├── PredictionPage.jsx   # Page 1: prediction + similar cases
│       │   ├── DatasetAnalyticsPage.jsx  # Page 2: full dataset explorer
│       │   └── TechnicalReportPage.jsx  # Page 3: technical report + PDF
│       ├── components/
│       │   ├── ImageUpload.jsx      # Drag-and-drop image input
│       │   ├── MetadataForm.jsx     # 19-field clinical form
│       │   ├── PredictionResult.jsx # Confidence ring + decomposition
│       │   ├── SimilarCases.jsx     # Top-10 training image gallery
│       │   ├── DatasetChat.jsx      # Floating chat widget (Page 2)
│       │   ├── ReportChat.jsx       # Floating chat widget (Page 3)
│       │   └── ui.jsx               # Shared UI primitives
│       ├── charts/
│       │   ├── AnalyticsCharts.jsx  # All Recharts components
│       │   ├── ProbabilityChart.jsx # Horizontal probability bars
│       │   └── theme.js             # Colour constants
│       ├── services/
│       │   └── api.js               # Typed fetch wrapper for all endpoints
│       └── styles/
│           └── global.css           # Design system (green medical theme)
│
├── src/                             # Core ML training pipeline
│   ├── config.py                    # Paths, hyperparameters, class names
│   ├── data.py                      # Metadata loading, split, features, text
│   ├── models.py                    # ImageBranch, TabularEncoder, TextEncoder, FusionModel
│   ├── train.py                     # Full training pipeline
│   ├── evaluate_test.py             # Held-out test evaluation (run once)
│   ├── validate.py                  # Leakage checks + comparison.csv
│   ├── sample_inference.py          # End-to-end held-out inference demo
│   └── app_smoke.py                 # Smoke tests for Streamlit prediction functions
│
├── models/                          # Trained model artifacts (not in git)
│   ├── image_branch.pt              # MobileNetV3-Small backbone + head
│   ├── tabular_encoder.pt           # TabularEncoder MLP
│   ├── tabular_rf.pkl               # RandomForest baseline
│   ├── text_encoder.pt              # TextEncoder MLP
│   ├── text_vectorizer.pkl          # TF-IDF vectorizer
│   ├── text_lr.pkl                  # Logistic Regression text baseline
│   ├── fusion_image_tabular.pt      # Image+tabular fusion head
│   ├── fusion_image_text.pt
│   ├── fusion_tabular_text.pt
│   └── fusion_image_tabular_text.pt
│
├── images/                          # PAD-UFES-20 images (not in git)
│   ├── imgs_part_1/   (extracted)
│   ├── imgs_part_2/   (extracted)
│   └── imgs_part_3/   (extracted)
│
├── experiments/                     # Improvement study (Phases 1–4)
│   └── architecture_a/
│       ├── artifacts/preprocessor.pkl
│       ├── manifests/split_manifest.json
│       └── improvement_study/
│           ├── app_phase4_fusion.py     # Phase 4 app entrypoint
│           ├── checkpoints/phase4/      # Fusion head checkpoints (5 seeds)
│           ├── configs/
│           └── results/                 # Phase 3 & 4 saved metrics
│
├── results/                         # Original pipeline results
│   ├── metrics.json                 # 7-experiment validation metrics
│   ├── test_metrics.json            # Held-out test results
│   ├── comparison.csv               # Summary table
│   └── run_info.json                # Hardware/library versions
│
└── docs/                            # Project documentation
    ├── architecture/
    │   └── ARCHITECTURE.md          # All Mermaid architecture diagrams
    ├── screenshots/                 # Application screenshots directory
    ├── PROJECT_OVERVIEW.md
    ├── TECHNICAL_ARCHITECTURE.md
    └── USER_GUIDE.md
```

---

## 🚀 Installation Guide

### Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.11+ | 3.14.2 tested |
| Node.js | 18+ | 22.x tested |
| npm | 8+ | 10.x tested |
| RAM | ≥ 8 GB | 10 GB used in CPU-only run |
| GPU | Optional | CUDA auto-detected if present |
| Ollama | Optional | For chat/narration features only |

### 1 — Clone the Repository

```bash
git clone https://github.com/enaceur-ahmed/MedCare.git
cd MedCare
```

### 2 — Python Dependencies

```bash
# Install root dependencies (ML stack)
pip install -r requirements.txt

# Install backend dependencies
pip install -r backend/requirements.txt
```

### 3 — Dataset Setup

The PAD-UFES-20 dataset must be downloaded separately (not included in the repository due to size).

```
# Expected structure after extraction:
images/
  imgs_part_1/   ← extract imgs_part_1.zip here
  imgs_part_2/   ← extract imgs_part_2.zip here
  imgs_part_3/   ← extract imgs_part_3.zip here
metadata.csv     ← place in project root
```

### 4 — Train Models (or use pre-trained artifacts)

If trained models are available in `models/`, skip this step.

```bash
# 1. Train all encoders and fusion heads (~21 min on CPU)
python -m src.train

# 2. Final held-out test evaluation (run once)
python -m src.evaluate_test

# 3. Validate split integrity and generate comparison.csv
python -m src.validate

# 4. End-to-end inference smoke test
python -m src.sample_inference
```

### 5 — Build the Similar-Cases Index

Required before the similar-cases feature works:

```bash
python -B -m backend.similar_cases --build
```

This embeds all 758 training images using the frozen image branch and writes `backend/artifacts/similar_cases_index.npz`.

### 6 — Frontend Build

```bash
cd frontend
npm install
npm run build   # production build to frontend/dist/
```

For development (with hot-reload):

```bash
npm run dev     # Vite dev server on :5173, proxies /api → :8000
```

### 7 — Start the Application

```bash
# Start the backend (from project root)
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**Development mode** (two terminals):
- Terminal 1: `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`
- Terminal 2: `cd frontend && npm run dev`
- Open: **http://localhost:5173**

**Production mode** (after `npm run build`):
- Backend serves `frontend/dist/` automatically
- Open: **http://127.0.0.1:8000**

### 8 — Optional: Ollama (Chat & Narration)

The chat assistants and similar-cases narration work without Ollama (they fall back to template text). To enable the LLM features:

```bash
# Install Ollama from https://ollama.com
ollama pull llama3.2:1b
# Keep Ollama running at http://127.0.0.1:11434
```

### 9 — Original Streamlit App

```bash
python -m streamlit run streamlit_app.py
# Open http://localhost:8501
```

---

## ⚙️ Configuration

### Environment Variables

No environment variables are required for the core application. All paths are resolved relative to the project root automatically.

The following settings in `src/config.py` may be adjusted:

```python
# src/config.py
DATA_ROOT = Path(r"C:/Users/HP/Desktop/projet2000")  # → set to your project root
BATCH_SIZE = 8      # reduce if RAM is limited
EPOCHS_IMAGE = 12   # image encoder training epochs
EPOCHS_FUSION = 15  # fusion head training epochs
DEVICE = "cuda"     # auto-detected; "cpu" if no GPU
```

### Key Constants (not secrets)

| Constant | Value | Location |
|---|---|---|
| Backend port | 8000 | `backend/main.py` |
| Frontend port | 5173 | `frontend/vite.config.js` |
| Fusion head seed | 42 | `backend/inference.py` |
| Split seed | 42 | `src/config.py` |
| Ollama URL | `http://127.0.0.1:11434` | `backend/similar_cases.py` |
| Max image size | 20 MB | `backend/inference.py` |
| Accepted image formats | PNG, JPEG | `backend/inference.py` |

### `.env.example`

No secrets are used or required. The application uses only local files and optionally a locally-running Ollama instance.

---

## 📖 Usage Guide

### Lesion Prediction (Page 1)

1. **Upload a photo**: drag-and-drop or browse for a PNG or JPEG lesion image (≤ 20 MB)
2. **Fill clinical fields**:
   - Required: **Age** (years) and **Anatomical region**
   - Optional: sex, Fitzpatrick skin type, diameters, and 13 yes/no clinical fields
   - Fields left as "Unknown" are imputed using training-split medians/modes
3. **Click "Analyser la lésion"**: the fusion model runs on the backend
4. **Read the results**:
   - The predicted class with its confidence ring
   - Full 6-class probability table
   - Certainty label (clear / moderate / uncertain)
   - Exact contribution of the image vs. clinical data to the predicted logit
   - Comparison with image-only and clinical-only single-modality predictions
5. **Similar cases panel**: the 10 training images whose image embedding is most similar to the uploaded photo, with optional LLM narration

### Dataset Analytics (Page 2)

Navigate to **Analyse des données** to explore:
- Key indicators (records, patients, images, classes)
- Class distribution and imbalance ratio
- Categorical variables (sex, Fitzpatrick, anatomical region)
- Numerical variables (age histogram, lesion diameters)
- Missing-value analysis and data quality
- Patient-level split composition
- Chat assistant (floating button, bottom right): ask questions about the dataset in French

### Technical Report (Page 3)

Navigate to **Rapport technique** to view:
- Full architecture diagram (from live checkpoint shapes)
- 50-experiment inventory (expandable detail cards)
- 17 training technique descriptions with effect sizes
- Performance charts with error bars across 5 seeds
- Confusion matrices (selectable per model)
- 9-phase engineering decision history
- Use **Imprimer / exporter en PDF** to save the full report as a PDF

---

## 📡 API Documentation

All endpoints are served by the FastAPI backend. Interactive docs at **http://127.0.0.1:8000/docs** when running.

### Core Prediction

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Server status, model loaded flag, all 4 checkpoint SHA-256 hashes |
| `GET` | `/api/schema` | 19 input field definitions + 6 class codes + accepted image formats |
| `POST` | `/api/predict` | **Main prediction** — multipart: `image` (file) + `metadata` (JSON string) |

**`POST /api/predict` response (abbreviated):**
```json
{
  "prediction": { "code": "BCC", "name": "Carcinome basocellulaire", "confidence": 0.823 },
  "probabilities": [{"code": "ACK", "probability": 0.051}, ...],
  "certainty": { "level": "clear", "label": "Résultat plutôt net" },
  "modality_analysis": {
    "image_logit": 1.42,
    "tabular_logit": 0.87,
    "bias_logit": -0.31,
    "decomposition_max_abs_error": 0.000003
  },
  "imputed_fields": ["fitz_pickerick", "diameter_2"],
  "disclaimer": "..."
}
```

### Dataset Analytics

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/dataset/overview` | KPIs, split sizes, patient overlap count, source file hashes |
| `GET` | `/api/dataset/class-distribution` | Per-class counts, percentages, per-split breakdown |
| `GET` | `/api/dataset/metadata-distribution` | Age histogram, sex, Fitzpatrick, region, clinical yes/no |
| `GET` | `/api/dataset/quality` | Missing-value table, duplicate counts, image audit |
| `GET` | `/api/dataset/structure` | Column-level description, role, type, completeness |

### Model Results

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/model/metrics` | Validation scores for 5 models (accuracy, macro-F1, balanced accuracy, ECE, NLL) |
| `GET` | `/api/model/per-class-metrics` | Per-class precision / recall / F1 for the app model (seed 42), mean ± SD over 5 seeds |
| `GET` | `/api/model/confusion-matrix` | 6×6 confusion matrix rebuilt from `predictions_val.csv` |

### Similar Cases

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/similar-cases/status` | Index metadata (n=758, K=10, embedding type) + LLM availability |
| `POST` | `/api/similar-cases` | Top-10 nearest training images (multipart: `image` + optional `predicted_code`) |
| `POST` | `/api/similar-cases/narration` | Same as above + LLM-generated French paragraph (Ollama optional) |
| `GET` | `/api/similar-cases/image/{img_id}` | Serve a training image (whitelisted: only index members) |

### Chat

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/dataset/chat/status` | Corpus size + LLM status |
| `POST` | `/api/dataset/chat` | Dataset Q&A — `{ "question": "...", "history": [...] }` |
| `GET` | `/api/report/chat/status` | Article availability + LLM status |
| `POST` | `/api/report/chat` | Article vs. project comparator — `{ "question": "...", "history": [...] }` |

### Technical Report

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/report/technical` | Full report: 50 experiments, 17 techniques, configurations, history, glossary |

---

## 📊 Model Performance

All metrics are **validation-split results** (787 records, never used for test). The validation set also guided modelling decisions in Phases 3 and 4, so these values are **optimistic** and do not represent independent test performance.

### Validation Results

| Model | Accuracy | Macro-F1 | Balanced Acc. | Notes |
|---|---|---|---|---|
| Image only (A-IMG) | 0.5947 | 0.5047 | — | MobileNetV3-Small, single run |
| Clinical only (A-TAB-NN) | 0.6798 | 0.5907 | — | TabularEncoder MLP, single run |
| Clinical only (A-TAB-RF) | 0.7116 | 0.5764 | — | RandomForest 300 trees |
| Fusion existing (A-FUSION) | 0.7154 | 0.6001 | — | Original single-seed head |
| **New fusion (F-IMGTAB-NEWHEAD)** | **0.7179 ± 0.0048** | **0.6036 ± 0.0051** | — | **5 seeds, app uses seed 42** |

### Held-Out Test Results (original 7-experiment pipeline)

| Experiment | Accuracy | Macro-F1 |
|---|---|---|
| Image only | 0.5564 | 0.4963 |
| Tabular only (RF) | 0.6680 | 0.4930 |
| Text only (TF-IDF+LR) | 0.6680 | 0.4216 |
| Image + Tabular | 0.6866 | 0.5683 |
| Image + Text | 0.6733 | 0.5671 |
| Tabular + Text | 0.6746 | 0.5952 |
| **Image + Tabular + Text** | **0.7118** | **0.6108** |

### Per-Class Metrics — App Model (Validation, Seed 42)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| ACK | 0.788 | 0.791 | 0.789 | 258 |
| BCC | 0.728 | 0.808 | 0.765 | 291 |
| MEL | 0.833 | 0.294 | 0.435 | 17 |
| NEV | 0.800 | 0.771 | 0.785 | 83 |
| SEK | 0.662 | 0.616 | 0.638 | 73 |
| SCC | 0.235 | 0.185 | 0.207 | 65 |

> MEL and SCC are the hardest classes. With only 17 MEL cases in validation, each case is worth ~6 recall points — these estimates carry wide uncertainty.

---

## 🧪 Testing

### Run the Backend Test Suite

```bash
# From the project root
python -m pytest -q -p no:cacheprovider backend/tests
```

The test suite (`backend/tests/test_api.py`) covers:
- Startup and all 4 SHA-256 hash verifications
- Tampered-hash rejection
- Schema correctness (19 inputs, correct option lists from the preprocessor)
- Prediction parity: API output matches `app_phase4_fusion.py` pipeline and saved `predictions_val.csv` to within 1e-6
- Exact modality decomposition verification
- Full input validation (required fields, range checks, type checks, unknown-field rejection)
- Image validation (empty, corrupt, unsupported formats)
- Dataset endpoint correctness against `metadata.csv` raw values
- Model endpoint correctness against saved `batch_summary.json` and `comparison.csv`
- Confirmation that the test split is **never loaded** by any backend module (source-code inspection)
- Technical report integrity (designed experiments never shown as trained, metrics match saved files)

### Run ML Pipeline Validation

```bash
python -m src.validate   # leakage check + checkpoint verification + comparison.csv
python -m src.app_smoke  # Streamlit prediction function smoke tests
```

### Verified Test Results

The following assertions pass on the reference run:
- `models/image_branch.pt` SHA-256: `28bac8da…` ✅
- Split patient overlap: 0 ✅
- Dataset records: 2,298 ✅
- Confusion matrix matches saved predictions: ✅
- Test split never referenced in backend source: ✅

---

## 🚢 Deployment

### Development (current default)

```bash
# Terminal 1 — Backend
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend dev server
cd frontend && npm run dev
```

Open **http://localhost:5173**. Vite proxies all `/api/*` calls to port 8000.

### Production (single-process)

```bash
# 1. Build the React app
cd frontend && npm run build && cd ..

# 2. Start the backend (serves frontend/dist/ automatically)
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open **http://127.0.0.1:8000**. The backend detects `frontend/dist/` and mounts it as a static SPA.

### Hardware Notes

- CPU-only mode is fully supported (auto-detected)
- Full trimodal training takes ~21 minutes on an AMD Ryzen 5 3550H (CPU only)
- Inference is fast: ~200–400 ms per prediction on CPU (embedding extraction + fusion forward pass)
- GPU (CUDA) is used automatically when available; `batch_size=8` fits a GTX 1650 4 GB

---

## 🔒 Security Considerations

### Authentication
This prototype has no authentication layer — it is designed for local research use only.

### Model Artifact Integrity
All 4 model artifacts are verified by SHA-256 at application startup. The backend refuses to serve any prediction if any hash mismatches:
```
models/image_branch.pt              → 28bac8da…
models/tabular_encoder.pt           → 3317a43c…
experiments/.../preprocessor.pkl    → e05dc6ef…
experiments/.../fusion_head.pt      → 4c0c7ac5…
```

### Data Protection
- No patient data is logged or stored by the web application
- Uploaded images are processed in memory and never written to disk
- The test split is never loaded by the web backend (enforced structurally and verified by the test suite)

### Input Validation
- All 19 clinical fields are validated with range, type, and allowed-value checks before reaching the model
- Image files are verified for format (PNG/JPEG only), size (≤ 20 MB), and readability
- Unknown fields in the metadata JSON are rejected with HTTP 422

### CORS
The API allows only `http://localhost:5173` and `http://127.0.0.1:5173` as CORS origins in development.

### No Secrets
No API keys, passwords, or tokens are used anywhere in this application.

---

## 🔭 Future Improvements

> The following are **proposed improvements**, not implemented features.

| Area | Proposal |
|---|---|
| **Image branch** | Fine-tuning strategies D-FT-PARTIAL, D-AUG-GEOM, D-IMB-WCE (designed in Phase 4, not executed) |
| **Class imbalance** | Weighted Cross-Entropy variants D-IMB-WCE, WeightedRandomSampler D-IMB-SAMPLER (designed) |
| **Calibration** | Temperature scaling on the fusion head to reduce ECE |
| **Explainability** | Grad-CAM saliency maps for the image branch (currently not available) |
| **External validation** | Independent dataset to test generalization beyond PAD-UFES-20 |
| **Authentication** | Add user authentication for multi-user deployments |
| **Containerization** | Docker + docker-compose for one-command deployment |
| **CI/CD** | Automated test pipeline on each commit |
| **Model registry** | MLflow or similar for experiment tracking |

---

## 👨‍💻 Author

**Ahmed Enaceur**  
[![GitHub](https://img.shields.io/badge/GitHub-enaceur--ahmed-181717?style=flat-square&logo=github)](https://github.com/enaceur-ahmed)

---

## 📄 License

No license file is present in this repository. This project is an **academic research prototype** built on the [PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1) dataset (CC BY 4.0).

> ⚠️ **This software is not a medical device and has not undergone clinical validation. It must not be used for clinical diagnosis, treatment decisions, or any patient-facing application.**
