# MedCare — Architecture Diagrams

All diagrams are built from the actual source code and running application.
Dimensions, model names, and checkpoint paths are verified against the live API (`/api/health`, `/api/report/technical`).

---

## 1. High-Level System Architecture

```mermaid
graph TB
    subgraph Client["Browser Client"]
        UI["React 18 SPA<br/>Vite · port 5173"]
    end

    subgraph Backend["FastAPI Backend · port 8000"]
        API["REST API<br/>backend/main.py"]
        INF["Inference Engine<br/>backend/inference.py"]
        ANA["Dataset Analytics<br/>backend/dataset_analytics.py"]
        SC["Similar Cases<br/>backend/similar_cases.py"]
        TR["Technical Report<br/>backend/technical_report.py"]
        DC["Dataset Chat (RAG)<br/>backend/dataset_chat.py"]
        RC["Report Chat (RAG)<br/>backend/report_chat.py"]
    end

    subgraph ML["ML Model Layer"]
        IMG["Image Branch<br/>MobileNetV3-Small<br/>models/image_branch.pt"]
        TAB["Tabular Encoder<br/>Linear 33→32→64<br/>models/tabular_encoder.pt"]
        PREP["Preprocessor<br/>artifacts/preprocessor.pkl"]
        FUS["Fusion Head<br/>Dropout(0.25)+Linear(640,6)<br/>Phase 4 seed 42"]
    end

    subgraph Data["Data Layer"]
        META["metadata.csv<br/>2,298 records · 1,373 patients"]
        IMGS["images/<br/>2,298 PNG files"]
        SPLIT["split_manifest.json<br/>758 / 787 / 753"]
        RESULTS["Saved Results<br/>Phase 3 & 4 artifacts"]
    end

    subgraph Optional["Optional LLM"]
        OLLAMA["Ollama · llama3.2:1b<br/>127.0.0.1:11434"]
    end

    UI -->|"/api/* HTTP"| API
    API --> INF
    API --> ANA
    API --> SC
    API --> TR
    API --> DC
    API --> RC
    INF --> IMG
    INF --> TAB
    INF --> PREP
    INF --> FUS
    SC --> IMG
    ANA --> META
    ANA --> SPLIT
    ANA --> RESULTS
    TR --> RESULTS
    SC --> IMGS
    DC -.->|"Optional narration"| OLLAMA
    RC -.->|"Optional narration"| OLLAMA
    SC -.->|"Optional narration"| OLLAMA
```

---

## 2. Multimodal Inference Pipeline

```mermaid
flowchart LR
    subgraph Inputs["Inputs"]
        IMG_IN["Lesion Photo\nPNG/JPEG ≤ 20 MB"]
        META_IN["19 Clinical Fields\nage, region, 13 yes/no,\n2 diameters, Fitzpatrick, sex"]
    end

    subgraph ImageBranch["Image Branch (frozen)"]
        RESIZE["Resize 224×224\nBilinear + ImageNet normalisation"]
        BACKBONE["MobileNetV3-Small\nbackbone.features"]
        POOL["Adaptive Average Pool"]
        EMB_IMG["Image Embedding\n576-D float32 vector"]
    end

    subgraph TabularBranch["Tabular Branch (frozen)"]
        IMPUTE["Imputation\nMedian (numeric) /\nMost-frequent (categorical)"]
        ENCODE_TAB["StandardScaler +\nOneHotEncoder\n→ 33 features"]
        MLP["Linear(33→32) ReLU\nDropout(0.2)\nLinear(32→64)"]
        EMB_TAB["Tabular Embedding\n64-D float32 vector"]
    end

    subgraph FusionHead["Fusion Head (trained Phase 4, seed 42)"]
        CONCAT["Concatenate\n576 + 64 = 640"]
        DROP["Dropout(0.25)"]
        LINEAR["Linear(640, 6)"]
        SOFTMAX["Softmax"]
        OUT["6 Class Probabilities\nACK · BCC · MEL · NEV · SEK · SCC"]
    end

    IMG_IN --> RESIZE --> BACKBONE --> POOL --> EMB_IMG
    META_IN --> IMPUTE --> ENCODE_TAB --> MLP --> EMB_TAB
    EMB_IMG --> CONCAT
    EMB_TAB --> CONCAT
    CONCAT --> DROP --> LINEAR --> SOFTMAX --> OUT
```

---

## 3. Frontend Application Structure

```mermaid
graph TD
    APP["App.jsx\nSidebar navigation\nHealth status indicator"]

    APP --> P1["Page 1: Prediction\nPredictionPage.jsx"]
    APP --> P2["Page 2: Dataset Analytics\nDatasetAnalyticsPage.jsx"]
    APP --> P3["Page 3: Technical Report\nTechnicalReportPage.jsx"]

    P1 --> C1["ImageUpload.jsx\nDrag-and-drop PNG/JPEG"]
    P1 --> C2["MetadataForm.jsx\n19 clinical input fields"]
    P1 --> C3["PredictionResult.jsx\nConfidence ring, class probs,\nmodality decomposition"]
    P1 --> C4["SimilarCases.jsx\nTop-10 training images\n+ LLM narration"]

    P2 --> C5["AnalyticsCharts.jsx\nHistogram, Donut, Bar, YesNo,\nRegion, Split charts"]
    P2 --> C6["DatasetChat.jsx\nFloating RAG chat widget"]

    P3 --> C7["ConfusionMatrix\nMetricCompare charts"]
    P3 --> C8["ReportChat.jsx\nArticle vs project comparator"]

    P1 & P2 & P3 --> API["api.js\nFetch wrapper → /api/*"]
```

---

## 4. API Endpoint Map

```mermaid
graph LR
    subgraph Core["Core Prediction"]
        P1["POST /api/predict\nimage + metadata → probabilities"]
        P2["GET /api/schema\n19 field definitions + class codes"]
        P3["GET /api/health\nmodel status + hash verification"]
    end

    subgraph Dataset["Dataset Analytics"]
        D1["GET /api/dataset/overview\nKPIs, split sizes, source hashes"]
        D2["GET /api/dataset/class-distribution\n6 classes, counts, per-split"]
        D3["GET /api/dataset/metadata-distribution\nAge, sex, Fitzpatrick, region, etc."]
        D4["GET /api/dataset/quality\nMissing values, duplicates, images"]
        D5["GET /api/dataset/structure\nPer-column description, role, type"]
    end

    subgraph SimilarCases["Similar Cases"]
        S1["POST /api/similar-cases\nTop-10 training images by cosine sim"]
        S2["POST /api/similar-cases/narration\n+ LLM paragraph (Ollama optional)"]
        S3["GET /api/similar-cases/image/{id}\nWhitelisted training image serve"]
        S4["GET /api/similar-cases/status\nIndex metadata + LLM availability"]
    end

    subgraph ModelResults["Model Results"]
        M1["GET /api/model/metrics\nValidation scores (5 models)"]
        M2["GET /api/model/per-class-metrics\n6-class precision/recall/F1"]
        M3["GET /api/model/confusion-matrix\n6×6 from saved predictions_val.csv"]
    end

    subgraph Chat["RAG Chat"]
        C1["POST /api/dataset/chat\nDataset-only Q&A (TF-IDF + Ollama)"]
        C2["POST /api/report/chat\nArticle vs project comparator"]
        C3["GET /api/dataset/chat/status\nLLM + corpus status"]
        C4["GET /api/report/chat/status\nArticle availability + LLM status"]
    end

    subgraph Report["Technical Report"]
        R1["GET /api/report/technical\n50 experiments, 17 techniques,\nconfigurations, history, glossary"]
    end
```

---

## 5. Data Split & Leakage Prevention

```mermaid
flowchart TD
    RAW["metadata.csv\n2,298 records · 1,373 patients · 6 classes"]

    RAW --> STRAT["StratifiedKFold n=3, seed=42\nStratified by patient primary diagnosis\nPatient-level grouping (no patient in 2 splits)"]

    STRAT --> TRAIN["Training Split\n758 records · 458 patients\nFold 0"]
    STRAT --> VAL["Validation Split\n787 records · 458 patients\nFold 1"]
    STRAT --> TEST["Test Split\n753 records · 457 patients\nFold 2"]

    TRAIN -->|"fit_transform"| PREP_FIT["Preprocessor fitted\nMedian imputation\nStandardScaler\nOneHotEncoder\n→ 33 features"]
    VAL -->|"transform only"| PREP_FIT
    TEST -->|"transform only (never re-fit)"| PREP_FIT

    TRAIN -->|"train encoders"| MODEL_TRAIN["Train:\n• MobileNetV3-Small head\n• TabularEncoder MLP\n• RandomForest\n• TextEncoder + TF-IDF LR"]
    VAL -->|"model selection"| MODEL_SEL["Phase 3 & 4 experiments\nBest head: F-IMGTAB-NEWHEAD seed 42\n(seed fixed before evaluation)"]
    TEST -->|"final evaluation only\n(src/evaluate_test.py)"| TEST_EVAL["Test results\nreported in README\nnever used for decisions"]

    MODEL_TRAIN --> FROZEN["Frozen encoders"]
    FROZEN -->|"embed train split"| TRAIN_EMB["Train embeddings\ncached for fusion training"]
    TRAIN_EMB -->|"train fusion head only"| FUSION["Fusion Head\nDropout(0.25)+Linear(640,6)"]
```

---

## 6. Similar Cases Retrieval

```mermaid
flowchart LR
    BUILD["python -B -m backend.similar_cases --build\n(one-time, offline)"]

    BUILD --> EMBED_TRAIN["Embed all 758 training images\nMobileNetV3-Small.forward_features\n→ 576-D L2-normalised vectors"]
    EMBED_TRAIN --> INDEX_NPZ["backend/artifacts/similar_cases_index.npz\nfeatures + img_ids + labels + patient_ids"]

    QUERY["POST /api/similar-cases\nUpload image + optional predicted class"]
    QUERY --> EMBED_Q["Embed query image\nsame encoder, same normalisation"]
    EMBED_Q --> COSINE["Cosine similarity\nquery × all 758 training vectors"]
    COSINE --> TOPK["Top K=10 neighbours"]
    TOPK --> RESPONSE["JSON response:\n• 10 image thumbnails\n• class counts\n• similarity scores\n• majority vote"]
    TOPK --> NARRATE["POST /api/similar-cases/narration\n(optional)"]
    NARRATE --> LLM["Ollama llama3.2:1b\nFrench paragraph"]
    LLM --> VERIFY["Automatic verification:\n• numbers match facts\n• class codes correct\n• no forbidden claims\n• French language"]
    VERIFY -->|"pass"| NARRATIONok["LLM text returned"]
    VERIFY -->|"fail (2 attempts)"| TEMPLATE["Template text fallback\n(deterministic, always correct)"]
```

---

## 7. RAG Chat Architecture

```mermaid
flowchart TD
    subgraph DatasetChat["Dataset Chat (Page 2)"]
        Q1["User question (French)"]
        GUARD1{"Off-topic?\nMedical advice?\nModel metrics?"}
        Q1 --> GUARD1
        GUARD1 -->|"yes"| REJECT1["Fixed refusal message"]
        GUARD1 -->|"no"| TFIDF1["TF-IDF retrieval\nword + char n-grams\nTop-4 fact sheets"]
        TFIDF1 --> LLM1["Ollama llama3.2:1b\nAnswer from extracts only"]
        LLM1 --> CHECK1["Verification:\n• numbers from sources only\n• class codes correct\n• no forbidden words\n• French language"]
        CHECK1 -->|"pass"| ANS1["Answer + source extracts"]
        CHECK1 -->|"fail"| FB1["Return raw extracts"]
    end

    subgraph ReportChat["Report Chat (Page 3)"]
        Q2["User question (French)"]
        Q2 --> DUAL["Dual retrieval:\n• Article PDF chunks (A1, A2…)\n• Project results (R1, R2…)"]
        DUAL --> LLM2["Ollama llama3.2:1b\nCompare article vs project"]
        LLM2 --> CHECK2["Verification:\n• numbers attributed to correct source\n• metric/class consistency\n• no fabricated numbers"]
        CHECK2 -->|"pass"| ANS2["Answer + comparability note"]
        CHECK2 -->|"fail"| FB2["Return raw extracts"]
    end

    CORPUS["Knowledge Base\n~50 French fact sheets\nfrom metadata.csv +\nsplit_manifest.json\n(dataset-only, no model facts)"]
    CORPUS --> TFIDF1
```

---

## 8. Deployment Architecture

```mermaid
graph TD
    subgraph Dev["Development Mode (current)"]
        VITE["Vite Dev Server :5173\nnpm run dev\nHMR + proxy /api → :8000"]
        UVICORN_DEV["Uvicorn :8000\npython -m uvicorn backend.main:app"]
        VITE <-->|"proxy"| UVICORN_DEV
    end

    subgraph Prod["Production Mode (after npm run build)"]
        UVICORN_PROD["Uvicorn :8000\nServes frontend/dist/ as static files\n+ all /api/* routes"]
        BROWSER["Browser"]
        BROWSER -->|"GET /"| UVICORN_PROD
        BROWSER -->|"POST /api/predict"| UVICORN_PROD
    end

    subgraph Files["Required Files (not in git)"]
        F1["models/*.pt / *.pkl\n~250 MB total"]
        F2["images/ (~2,298 PNG)"]
        F3["metadata.csv"]
        F4["experiments/ results & checkpoints"]
    end

    UVICORN_DEV --> Files
    UVICORN_PROD --> Files
```
