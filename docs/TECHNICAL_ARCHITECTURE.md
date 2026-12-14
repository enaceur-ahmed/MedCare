# MedCare — Technical Architecture Reference

All values in this document are verified against the running application (`/api/health`, `/api/report/technical`, checkpoint state dicts).

---

## 1. Model Artifacts

### 1.1 Image Branch — `models/image_branch.pt`

| Property | Value |
|---|---|
| Architecture | MobileNetV3-Small (`backbone.features` only) + AdaptiveAvgPool2d + Linear head |
| Pre-training | ImageNet (`IMAGENET1K_V1` via torchvision) |
| Fine-tuning | Full (all layers), Adam lr=1e-3, batch=8, 12 epochs, no augmentation |
| Input | RGB image resized to 224×224, normalised with ImageNet mean/std |
| Embedding dim | 576 (output of `backbone.features` after pooling) |
| Head | Linear(576, 6) |
| Trainable params (used) | Verified from checkpoint state dict |
| SHA-256 | `28bac8dae2b85a5821c81fbf987bf95245efba85297950fd26a011e2c7f24aed` |
| Training seed | Not fixed in `src/train.py` |

### 1.2 Tabular Encoder — `models/tabular_encoder.pt`

| Property | Value |
|---|---|
| Architecture | Linear(33, 32) → ReLU → Dropout(0.2) → Linear(32, 64) |
| Input | 33 preprocessed features (17 numeric + 2×OHE for sex/region) |
| Embedding dim | 64 |
| Head | Linear(64, 6) |
| Training | Adam lr=1e-3, batch=8, 25 epochs |
| SHA-256 | `3317a43c24f635ee0844692d07617b8513a20b6ed92c9279601701c46071f18c` |

### 1.3 Preprocessor — `experiments/architecture_a/artifacts/preprocessor.pkl`

A scikit-learn `ColumnTransformer` with two pipelines:

| Sub-pipeline | Columns | Steps |
|---|---|---|
| Numeric (17) | age, 13 binary yes/no, diameter_1, diameter_2, fitspatrick | SimpleImputer(median) → StandardScaler |
| Categorical (2) | gender, region | SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown="ignore") |

Output dimension: 17 + 2 + 14 = **33 features**  
Fitted on training split (758 records) only.  
SHA-256: `e05dc6eff4668f9518826be89a2982a83921818ab855ef2d3574a6b0405be710`

### 1.4 Fusion Head — Phase 4 F-IMGTAB-NEWHEAD seed 42

| Property | Value |
|---|---|
| Path | `experiments/.../checkpoints/phase4/F_fusion/F-IMGTAB-NEWHEAD/seed_42/fusion_head.pt` |
| Architecture | Dropout(0.25) → Linear(640, 6) |
| Input | 576 (image embedding) ‖ 64 (tabular embedding) = 640 |
| Output | 6 logits → softmax |
| Trainable params | 640 × 6 + 6 = **3,846** |
| Training | Adam lr=1e-3, batch=8, 15 epochs; branches frozen |
| Validation macro-F1 (seed 42) | 0.6033 |
| SHA-256 | `4c0c7ac542ea90f3d9280b1157728884a8c46c51344a4ae86c4f2a1f5ccd6a66` |

---

## 2. Inference Pipeline — Exact Steps

```
1. Image validation
   - Format: PNG or JPEG only
   - Size: ≤ 20 MB
   - Readable by PIL

2. Image preprocessing
   - PIL.Image.open() → convert("RGB") → resize(224, 224, BILINEAR)
   - arr = np.array / 255.0  →  permute(C, H, W)
   - Normalise: (tensor - mean) / std  (ImageNet stats)

3. Clinical record construction (backend/inference.py::FusionPredictor.build_record)
   - age:        required, float, range [0, 120]
   - region:     required, categorical, 14 allowed values
   - 13 binary:  "yes"/"true"/"1" → 1.0, "no"/"false"/"0" → 0.0, missing → None
   - fitz:       optional integer 1–6
   - diameter_1/2: optional float 0–100

4. Tabular preprocessing
   - preprocessor.pkl.transform([record])  →  33-feature float32 array
   - Missing values replaced by training-split medians/modes

5. Tabular embedding
   - TabularEncoder.forward(x)  →  64-D float32

6. Image embedding
   - ImageBranch.forward_features(tensor)  →  576-D float32

7. Fusion forward pass
   - concat([576, 64])  →  Dropout(0.25, eval=inactive)  →  Linear(640, 6)  →  softmax  →  6 probs

8. Modality decomposition (exact, not estimated)
   - W = fusion_head.weight  shape (6, 640)
   - w_img = W[:, :576],  w_tab = W[:, 576:]
   - img_logit[c] = w_img[c] @ img_emb
   - tab_logit[c] = w_tab[c] @ tab_emb
   - bias_logit[c] = head.bias[c]
   - Verification: max|softmax(logits) - api_probs| < 1e-5
```

---

## 3. Similar Cases Index

| Property | Value |
|---|---|
| Index size | 758 training images |
| Embedding | `ImageBranch.forward_features` → 576-D, L2-normalised |
| Similarity | Cosine (dot product of L2-normalised vectors) |
| K | 10 (fixed before validation evaluation) |
| Validation performance | Accuracy ~0.60, macro-F1 ~0.44 (kNN majority vote on 787 val images) |
| Hash protection | Index NPZ hash stored in `similar_cases_index.json`; re-verified on each request |

---

## 4. RAG Chat System

### Dataset Chat Knowledge Base (50+ documents)

| Sheet type | Count | Content |
|---|---|---|
| Overview | 1 | Total records, patients, images, classes |
| Class profiles | 7 | Per-class age, sex, region, Fitzpatrick, symptoms, biopsied counts |
| Demographic | 4 | Age histograms, sex breakdown, Fitzpatrick, region details |
| Clinical yes/no | 13 | Per-variable Oui/Non/Inconnu counts |
| Quality | 2 | Missing values, duplicates |
| Split | 1 | Train/val/test sizes per class |
| Column descriptions | ~26 | Description, role, type, completeness per column |

### Retrieval

TF-IDF (`FeatureUnion` of word 1-2grams + character 3-5grams) over accent-normalised French text, with keyword routing boosting (+0.25) for matched topic sheets, top-4 retrieved.

### Generation Verification (7 checks)

| Check | Description |
|---|---|
| `numbers_from_sources_only` | Every number in the answer appears in the retrieved extracts |
| `numbers_with_the_right_meaning` | Numbers attributed correctly (Oui/Non/patients/records) |
| `no_unverifiable_negative_claim` | No "il n'y a pas…" without a number |
| `class_codes_from_sources_only` | Class codes only from retrieved sheets |
| `no_forbidden_content` | No treatment advice, medical recommendations |
| `french` | Fewer than 2 English function words |
| `length_ok` | 10–1500 characters |

If either attempt (seeds 42, 43) fails all 7 checks, raw extracts are returned instead.

---

## 5. Frontend Architecture

### Design System

The application uses a pure CSS custom-property design system (no CSS framework):

| Token | Value | Use |
|---|---|---|
| `--green-dark` | `#356b48` | Primary brand, buttons, active nav |
| `--green-soft` | `#dcefe1` | Card backgrounds, chips |
| `--bg` | `#ffffff` | Page background |
| `--bg-2` | `#f4faf5` | Sidebar, explain boxes |
| `--border` | `#e3ebe5` | Card borders, table separators |
| `--radius` | `14px` | Card corner radius |

### Routing

Hash-based (`window.location.hash`), no React Router dependency:
- `#/prediction` → PredictionPage
- `#/donnees` → DatasetAnalyticsPage
- `#/rapport` → TechnicalReportPage

### API Communication

All API calls go through `src/services/api.js`, a typed `fetch` wrapper that:
- In development: Vite proxies `/api/*` → `http://127.0.0.1:8000`
- In production: same origin (`frontend/dist/` served by the backend)
- Throws user-visible French error messages for network failures and HTTP errors

---

## 6. Backend Module Dependency Graph

```
main.py
  ├── inference.py
  │     └── app_phase4_fusion.py (experiments/…/improvement_study/)
  │           └── src/data.py, src/models.py
  ├── dataset_analytics.py
  │     └── metadata.csv, split_manifest.json, improvement_study/results/
  ├── similar_cases.py
  │     ├── inference.py
  │     └── backend/artifacts/*.npz
  ├── dataset_chat.py
  │     └── dataset_analytics.py
  ├── report_chat.py
  │     ├── technical_report.py
  │     └── docs/article/*.pdf  (optional)
  └── technical_report.py
        └── models/*.pt, improvement_study/results/
```

---

## 7. Test Coverage Summary

| Test file | Focus |
|---|---|
| `test_api.py` | Full API: startup, hashes, parity, validation, analytics, report integrity |
| `test_dataset_chat.py` | Fact-sheet accuracy, verification logic, off-topic routing |
| `test_report_chat.py` | Dual-source retrieval, number attribution, comparability note |
| `test_similar_cases.py` | Index build/load, cosine search, narration verification |

Key assertions verified in CI:
- Prediction parity with `app_phase4_fusion.py` to within 1e-6 on 16 validation examples
- Modality decomposition max absolute error < 1e-5
- Test split never referenced in backend source code
- Confusion matrix rebuilt from CSV matches saved `metrics.json`
