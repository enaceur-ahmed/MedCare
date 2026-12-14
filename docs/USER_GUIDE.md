# MedCare — User Guide

> **Reminder**: MedCare is a research prototype. All predictions are for research purposes only and must never be used for clinical decisions.

---

## Starting the Application

### Quick Start (Development)

```bash
# Terminal 1 — Backend (from project root)
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend
cd frontend
npm run dev
```

Open **http://localhost:5173** in your browser.

Expected startup message in Terminal 1:
```
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

The sidebar will show **"Modèle chargé · empreintes vérifiées"** (Model loaded · hashes verified) when the backend is ready.

### Quick Start (Production)

```bash
cd frontend && npm run build && cd ..
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**.

---

## Page 1 — Lesion Prediction

**Navigation**: click **Prédiction** in the left sidebar (or navigate to `#/prediction`).

### Step 1: Upload a Lesion Photo

- Click the upload zone or drag a PNG/JPEG file onto it
- The image must be ≤ 20 MB
- A close-up photo of a single lesion gives the best results
- Once uploaded, a preview is shown; use **Remplacer** to swap it or **Supprimer** to remove it

### Step 2: Fill in Clinical Information

The form has 19 fields grouped into sections:

**Required fields (marked with ★):**
| Field | Type | Notes |
|---|---|---|
| Âge | Number (0–120 years) | Patient age in full years |
| Région anatomique | Dropdown | 14 anatomical regions (Abdomen, Bras, Dos, Thorax, Oreille, Visage, Pied, Avant-bras, Main, Lèvre, Cou, Nez, Cuir chevelu, Cuisse) |

**Optional fields:**
| Field | Type | Notes |
|---|---|---|
| Sexe | Dropdown | Homme / Femme / Inconnu |
| Phototype de Fitzpatrick | Number (1–6) | Skin type scale I (very fair) to VI (darkest) |
| Diamètre 1 | Number (mm) | Largest diameter of the lesion |
| Diamètre 2 | Number (mm) | Perpendicular diameter |
| Tabagisme | Yes / No / Unknown | Smoking status |
| Consommation d'alcool | Yes / No / Unknown | Alcohol consumption |
| Exposition aux pesticides | Yes / No / Unknown | |
| Accès à l'eau courante | Yes / No / Unknown | |
| Raccordement à l'assainissement | Yes / No / Unknown | |
| Antécédent de cancer cutané | Yes / No / Unknown | |
| Antécédent de cancer | Yes / No / Unknown | Any cancer history |
| Démangeaisons | Yes / No / Unknown | Lesion itches |
| Croissance | Yes / No / Unknown | Lesion has grown |
| Douleur | Yes / No / Unknown | Lesion is painful |
| Modification | Yes / No / Unknown | Lesion has changed |
| Saignement | Yes / No / Unknown | Lesion has bled |
| Élévation | Yes / No / Unknown | Lesion is raised |

Fields left as **Inconnu** (Unknown) are imputed using training-split statistics (medians for numeric fields, most-frequent value for categorical fields). Every imputed field is listed in the response.

### Step 3: Run the Analysis

Click **Analyser la lésion**. Processing takes approximately 200–400 ms on CPU.

### Reading the Results

**Result card** (top):
- The predicted class code (e.g., **BCC**) and its full name
- A confidence ring showing the percentage assigned to the top class
- A certainty badge: **Résultat plutôt net** (clear), **Modérément net** (moderate), or **Incertain** (uncertain)
- The second-ranked class and its probability
- Any fields that were imputed

**Probability chart**: horizontal bars for all 6 classes in descending order.

**Plain-language explanation** (5 questions):
1. What class did the model propose?
2. What does that class represent?
3. How confident is the model?
4. Are there notable alternatives?
5. What should the clinician take away?

**Detailed explanation** (expandable):
- Full 6-class probability table with validation recall/precision for context
- Exact logit decomposition: how much the photo vs. clinical data contributed to choosing the top class over the second
- Single-modality comparisons: what would image-only or clinical-only models predict?
- Known error patterns from the validation confusion matrix
- Model limitations

**Similar cases panel** (loads after prediction):
- 10 training images whose 576-D image embedding is most cosine-similar to the uploaded photo
- Each thumbnail shows its true training label, similarity score, age, region, and lesion diameter
- A summary paragraph (from Llama 3.2 1B via Ollama if available, otherwise template text)
- The reliability of this retrieval measured on the validation set is shown at the bottom

> ⚠️ Similar visual appearance in the model's embedding space does not equal clinical similarity. These images are illustrative only.

---

## Page 2 — Dataset Analytics

**Navigation**: click **Analyse des données** in the sidebar.

This page shows verified statistics about the PAD-UFES-20 dataset. All numbers come directly from `metadata.csv` and the frozen split manifest.

### Sections

| Section | Content |
|---|---|
| Indicateurs clés | 8 KPI tiles: records, patients, images, classes, variables, missing values, duplicates, completeness |
| Répartition des classes | Bar chart + table + stacked proportion bar |
| Structure | Column-level table: description, role, type, completeness for all 26 columns |
| Variables catégorielles | Sex donut chart, Fitzpatrick bar, region stacked chart, clinical yes/no bars |
| Variables numériques | Age histogram, age by class table, two diameter histograms |
| Valeurs manquantes | Missing-value bar chart, records-per-patient chart, image audit |
| Découpage | Split proportion bar + table, class-per-split chart |

### Chat Assistant

A floating chat button (bottom right, bot icon) opens the **RAG dataset assistant**. Ask questions in French such as:
- *"Combien de patients ont un mélanome ?"*
- *"Quelle est la région anatomique la plus fréquente pour le BCC ?"*
- *"Combien de valeurs manquantes y a-t-il pour le diamètre ?"*
- *"Quel est le phototype le plus fréquent ?"*

The assistant:
- Uses only retrieved fact sheets (never invents numbers)
- Refuses questions about model performance or medical advice
- Shows the source extracts it used
- Falls back to raw extracts if the LLM answer fails automatic verification

---

## Page 3 — Technical Report

**Navigation**: click **Rapport technique** in the sidebar.

### Table of Contents

The report has 9 numbered sections with a click-to-scroll table of contents at the top:
1. Architecture — interactive diagram + branch detail cards
2. Inventaire des modèles — 50 experiments in expandable cards, grouped by category
3. Techniques — 17 training techniques with executed/designed status and effect-size tables
4. Configurations — hyperparameter tables for every training run
5. Performances — accuracy/F1/balanced-accuracy comparison charts with error bars
6. Historique — 9-phase timeline with facts and interpretations
7. Configuration finale — exact artifacts used by the app with SHA-256 snippets
8. Glossaire — 22 technical terms explained in plain French
9. Export — PDF export button

### Model Detail Cards (Section 2)

Each of the 50 experiments/models has an expandable card showing:
- Identifier, phase, architecture, modality, dimensions, parameter count
- Training status (executed / designed-only / invalidated)
- Checkpoint path
- Performance metrics with per-class table (if executed)
- Role in the project

### Performance Charts (Section 5)

Three bar charts (accuracy, macro-F1, balanced accuracy) comparing 8 main models. Error bars show ± 1 SD over multiple seeds where available. A model selector dropdown lets you view the per-class bar chart and confusion matrix for any evaluated model.

### PDF Export

Click **Imprimer / exporter en PDF** in the page header or Section 9. The browser print dialog opens. Choose **Save as PDF** (or equivalent). All collapsible sections are automatically expanded for the print view.

### Chat Assistant (Report)

A floating chat button (bottom right) opens the **report comparator chat**. It answers questions that compare the reference article (if placed in `docs/article/` as a PDF) with the project's own results. Without the article PDF, it answers only from the project results. Example questions:
- *"Quel est le macro-F1 de notre modèle de fusion ?"*
- *"Quelle est l'exactitude équilibrée de F-IMGTAB-NEWHEAD ?"*
- *"Le rappel de MEL est-il meilleur dans notre projet ?"*

---

## Common Issues

| Symptom | Likely Cause | Solution |
|---|---|---|
| "Serveur hors ligne" in sidebar | Backend not running | Start `uvicorn backend.main:app …` |
| "L'index des cas similaires n'a pas été construit" | Index not built yet | Run `python -B -m backend.similar_cases --build` |
| Prediction takes > 60 s | First request warms up PyTorch JIT on CPU | Wait; subsequent requests are faster |
| Chat assistant says "Modèle de langage local indisponible" | Ollama not running or model not pulled | Start Ollama and run `ollama pull llama3.2:1b`; chat still works with template text |
| "RuntimeError: hash verification failed" on startup | Model artifact modified or corrupted | Restore the original `models/image_branch.pt` from the trained checkpoint |
| No images in similar cases | `images/` directory not extracted | Extract `imgs_part_*.zip` to `images/imgs_part_*/` |

---

## Keyboard Navigation

- **Tab** / **Shift+Tab**: navigate form fields and buttons
- **Enter** / **Space**: activate buttons and dropdowns
- **Escape**: close the chat panel
- Collapsible sections in the technical report respond to keyboard activation
