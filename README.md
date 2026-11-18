# Automotive Safety Intelligence

**Vehicle Complaint Analysis Using Text Mining and Machine Learning**

A Python-based Text & Web Mining research project using a **70,000-complaint sample** derived from the U.S. National Highway Traffic Safety Administration (NHTSA) Office of Defects Investigation (ODI) complaint database.

The workflow covers **data acquisition, dataset auditing, exploratory analysis, text preprocessing, TF-IDF, NMF topic modeling, multi-label vehicle-component classification, similarity-based complaint retrieval, and a Streamlit dashboard prototype**.

> **Project status (November 2026):** Dataset audit, 12-topic NMF experiment, and ten-label classifier results were reviewed from executed notebook exports (01, 02, 06, 07). The developer reports that the **Dashboard V2 pages through Phase 3 run locally**, including interactive analytics, complaint browsing, classification and similarity search. The Phase 4 **Research & Evaluation** module has been designed, but its actual installed state and exported retrieval metrics have not been independently inspected. Human-judged relevance scores and public deployment are **not** claimed as complete. This is a local academic research prototype, not a vehicle diagnostic tool.

---

## Contents

1. [What the project does](#1-what-the-project-does)
2. [Dataset: official source and scope](#2-dataset-official-source-and-scope)
3. [Tools, algorithms, and system architecture](#3-tools-algorithms-and-system-architecture)
4. [Repository structure](#4-repository-structure)
5. [Installation and environment setup](#5-installation-and-environment-setup)
6. [Notebook-by-notebook walkthrough (01–09)](#6-notebook-by-notebook-walkthrough-0109)
7. [Measured findings](#7-measured-findings)
8. [Run the Streamlit dashboard](#8-run-the-streamlit-dashboard)
9. [Dashboard V2 pages and expected behavior](#9-dashboard-v2-pages-and-expected-behavior)
10. [Testing and validation](#10-testing-and-validation)
11. [Troubleshooting](#11-troubleshooting)
12. [Research limitations and responsible use](#12-research-limitations-and-responsible-use)
13. [Reproducibility, artifact management, and sharing](#13-reproducibility-artifact-management-and-sharing)
14. [Final verification and remaining work](#14-final-verification-and-remaining-work)
15. [References and data attribution](#15-references-and-data-attribution)

---

## 1. What the project does

Vehicle owners submit complaints describing mechanical, electrical, braking, steering, restraint-system, and other problems. These records contain useful free-text narratives, but a large collection is difficult to inspect manually.

**Research goal:** evaluate how classical natural-language-processing and machine-learning methods can organize and explore these complaints, without treating self-reported complaints as verified engineering diagnoses.

The project addresses four practical questions:

| Research question | Method | Output |
|---|---|---|
| Which automotive problems and terms recur in complaint narratives? | Exploratory analysis, n-grams, TF-IDF | Frequency tables, document-frequency tables, vocabulary analysis |
| What latent themes appear in the language, without predefined categories? | Non-negative Matrix Factorization (NMF) | Topic keywords, dominant topics, topic trends, component–topic associations |
| Can the narrative suggest relevant NHTSA vehicle-component categories? | Multi-label One-vs-Rest Logistic Regression | Up to 10 component-label predictions, evaluation metrics |
| Which historical complaints use similar descriptions? | Sparse TF-IDF/Binary BoW and cosine similarity | Ranked complaint IDs, similarity scores, metadata filters |

The result includes an **interactive Streamlit dashboard (V2)** integrating the research outputs. The developer reports local functionality; no public deployment or independent end-to-end browser test is claimed here. It is **not a vehicle safety assessment or diagnostic system**.

### Pipeline at a glance

```mermaid
flowchart TD
    A[NHTSA complaint ZIP archives] --> B[Inspect 51-column schema]
    B --> C[Filter vehicle records and aggregate by ODINO]
    C --> D[Audit, text deduplication and sample 70,000]
    D --> E[Explore data and normalize complaint text]
    E --> F[TF-IDF and text feature engineering]
    F --> G[NMF topic discovery]
    E --> H[Train/test-separated multi-label classification]
    E --> I[TF-IDF / BoW similarity retrieval]
    G --> J[Streamlit dashboard prototype]
    H --> J
    I --> J
```

---

## 2. Dataset: official source and scope

### 2.1 Source and direct links

**Publisher:** National Highway Traffic Safety Administration (NHTSA), U.S. Department of Transportation.  
**Source:** Office of Defects Investigation (ODI), consumer/vehicle-owner complaints.

- **Official NHTSA dataset portal:** https://www.nhtsa.gov/nhtsa-datasets-and-apis
- **Official complaint field dictionary (`CMPL.txt`):** https://static.nhtsa.gov/odi/ffdd/cmpl/CMPL.txt
- **2020–2024 archive:** https://static.nhtsa.gov/odi/ffdd/cmpl/COMPLAINTS_RECEIVED_2020-2024.zip
- **2025–2026 archive:** https://static.nhtsa.gov/odi/ffdd/cmpl/COMPLAINTS_RECEIVED_2025-2026.zip

These are the **two archive names used by our data-audit notebook**. NHTSA periodically updates the public archives; downloading them again later may yield **different counts**. The numbers below describe the snapshot processed for this project, **not the current live contents of NHTSA**.

### 2.2 Why there are multiple rows for a complaint

The source is a **tab-delimited flat file with 51 fields** (the documented layout includes fields added in April 2026). A single complaint reference number, `ODINO`, can appear in multiple component rows. We therefore **aggregate complaint-component rows into unique complaints** before sampling.

Important source fields include:

| NHTSA field | Meaning | Research use |
|---|---|---|
| `ODINO` | Complaint reference number, potentially repeated across component rows | `complaint_id` / aggregation key |
| `CMPLID` | NHTSA internal sequence number; distinct from `ODINO` | Raw record reference |
| `MAKETXT`, `MODELTXT`, `YEARTXT` | Vehicle make, model, model year | Filtering / descriptive comparisons |
| `LDATE` | Complaint receipt date | Time-based analysis |
| `FAILDATE` | Reported incident date | Contextual metadata |
| `COMPDESC` | Vehicle-component description | Official, potentially multi-label component tags |
| `CDESCR` | Free-text complaint narrative | Text mining, topic modeling, classification, retrieval |
| `CRASH`, `FIRE`, `MILES`, `INJURED`, `DEATHS` | Reported incident attributes | Descriptive metadata only |
| `PROD_TYPE` | Product type | Vehicle-only filtering |

**Crucial:** NHTSA complaints are allegations/reports, not verified diagnoses or rates of failure across the vehicles on the road.

### 2.3 Actual data audit and selection

The executed Notebook 02 export reported:

| Stage | Records / complaints |
|---|---:|
| Raw rows loaded from both ZIP archives | **629,231** |
| Rows classified as vehicle/component records | **620,604** |
| Unique vehicle complaints after `ODINO` aggregation | **431,199** |
| Complaints with a narrative of at least 20 words | **394,662** |
| Additional normalized duplicate narratives excluded | **2,706** |
| Eligible unique complaints | **391,956** |
| Reproducibly sampled research dataset | **70,000** |

The source audit used a **2020-01-01 through 2026-11-04** receipt-date window, a minimum of **20 narrative words**, and a random sampling seed of **42**. The final sampled dataset included **209 source manufacturer-name values** and a **median narrative length of 93 words**.

The two archives contributed **418,884 + 210,347 raw rows**, of which **413,239 + 207,365** were vehicle rows. These are **row counts**; they are not interchangeable with unique complaints.

### 2.4 Original processed dataset columns

Notebook 02 saved:

`data/processed/vehicle_complaints_70k.parquet`

Its **17 columns** are:

```text
complaint_id
make
model
model_year
received_date
incident_date
complaint_text
component_labels
component_count
source_row_count
crash_reported
fire_reported
mileage_at_failure
reported_injuries
reported_deaths
word_count
character_count
```

`component_labels` contains **multiple official labels separated by ` | `**, so a complaint can belong to several component categories. Component assignment totals can exceed 70,000; component percentages should not be forced to sum to 100%.

The original raw `complaint_text` field may contain identifying information. **Do not publish it without privacy review.**

---

## 3. Tools, algorithms, and system architecture

### 3.1 Python and libraries

The workflow uses:

- **Python** — data processing and application logic.
- **Jupyter** — the nine sequential research notebooks.
- **pandas / NumPy** — tabular data, validation, transformations, and metrics.
- **SciPy sparse matrices** — memory-efficient text representations and search.
- **scikit-learn** — `CountVectorizer`, `TfidfVectorizer`, `NMF`, `GroupShuffleSplit`, `OneVsRestClassifier`, `LogisticRegression`, and evaluation metrics.
- **Matplotlib / Altair** — notebook charts and interactive dashboard visualizations.
- **joblib** — model/vectorizer serialization.
- **Parquet / pyarrow** — compact dataset and model-metadata storage.
- **Streamlit** — the interactive six-page dashboard; V2 adds modular page implementations.
- **uv** — Python environment and dependency management on the development machine.

**Exact package versions have not been supplied as a verified requirements list.** Use the repository's actual `pyproject.toml` and `uv.lock` if present; do not claim a version set has been reproduced unless you test it.

### 3.2 Three machine-learning components

**A. NMF topic modeling (unsupervised):**

For a nonnegative TF-IDF document-term matrix `X`, learn nonnegative document-topic weights `W` and topic-term weights `H`:

```text
X ≈ W × H
```

Topics are interpreted using high-weight words and representative complaints. Topic weights are **not calibrated probabilities**.

**B. Multi-label component classification (supervised):**

Use training-only unigram/bigram TF-IDF features and independent binary Logistic Regression classifiers for ten NHTSA component labels. A complaint may be assigned more than one label, or none of the ten supported labels. Thresholds are selected on validation data and evaluated once on the held-out test partition.

**C. Similarity retrieval (information retrieval):**

Represent complaints using normalized sparse vectors. For a query `q` and indexed complaint `d`, rank using cosine similarity:

```text
cosine(q, d) = dot(q, d) / (norm(q) * norm(d))
```

For L2-normalized vectors, a dot product produces the same ranking. **Lexical similarity does not prove the same mechanical failure.**

### 3.3 Dashboard V2 architecture

The initial Notebook 09 application was extended in multiple phases. The current modular source layout is:

- `app/streamlit_app.py` — Streamlit configuration, cached data/model loaders, shared sidebar state and route dispatch. It may still contain older unreachable page implementations; cleanup is optional and must not change results.
- `app/core.py` — query text normalization, component predictions and sparse top-K retrieval.
- `app/analytics_v2.py` — interactive Overview and Complaint Explorer; reads metadata, not raw narratives.
- `app/research_pages_v2.py` — NMF Topic Explorer, classifier display, threshold-aware visualizations and classifier-to-search handoff.
- `app/retrieval_v2.py` — metadata filtering, TF-IDF similarity explanations from shared feature contributions, and CSV result export.
- `app/research_evaluation_v2.py` — optional Phase 4 research/evaluation page; reads exported CSVs when installed. Its successful execution is not independently confirmed.
- `.streamlit/config.toml` — optional commit-safe theme; **never** commit `.streamlit/secrets.toml`.

`st.session_state['retrieval_query_text']` passes a complaint description from the classifier to the search page. Models are read from disk via cached resource loaders; they are **not retrained on each dashboard interaction**. Source code is version-controlled; model binaries, processed complaints and generated results are omitted from Git by default (see `.gitignore`).

---

## 4. Repository structure

The intended repository structure, after the notebooks and V2 upgrades have generated their outputs, is:

```text
text-web-mining-project/
├── README.md
├── .gitignore
├── pyproject.toml
├── uv.lock                        # commit if present
├── .streamlit/
│   ├── config.toml                # optional UI theme; commit
│   └── secrets.toml               # private; DO NOT commit
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_full_dataset_audit.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_text_preprocessing.ipynb
│   ├── 05_tfidf_exploratory_text_mining.ipynb
│   ├── 06_nmf_topic_modeling.ipynb
│   ├── 07_multilabel_component_classification.ipynb
│   ├── 08_similarity_search_retrieval.ipynb
│   └── 09_interactive_dashboard.ipynb
├── app/
│   ├── streamlit_app.py
│   ├── core.py
│   ├── analytics_v2.py
│   ├── research_pages_v2.py
│   ├── retrieval_v2.py
│   └── research_evaluation_v2.py # Phase 4, if installed
├── data/
│   ├── raw/                       # downloaded NHTSA archives; ignored
│   ├── processed/                 # 70K Parquet files; ignored
│   │   ├── vehicle_complaints_70k.parquet
│   │   └── vehicle_complaints_70k_prepared.parquet
│   └── results/                   # notebook results; ignored
│       ├── preprocessing/
│       ├── tfidf/
│       ├── nmf/
│       ├── classification/
│       ├── retrieval/
│       └── dashboard/
│           ├── manufacturer_counts.csv
│           ├── component_counts.csv
│           └── year_counts.csv
├── models/                        # generated artifacts; ignored
│   ├── tfidf/
│   ├── nmf/
│   ├── classification/
│   │   ├── component_classifier.joblib
│   │   ├── classification_tfidf.joblib
│   │   └── component_thresholds.npy
│   └── retrieval/
│       ├── retrieval_full_tfidf.joblib
│       ├── retrieval_full_matrix.npz
│       └── retrieval_full_row_mapping.parquet
└── .venv/                         # local environment; ignored
```

Some files above are generated only if their notebook or V2 implementation has been run. The Phase 4 file is optional until that integration is complete. **A source-only Git clone will not run the dashboard until the ignored datasets, results and model files are regenerated or provisioned separately.**

---

## 5. Installation and environment setup

### 5.1 Requirements

- Windows development environment (the recorded notebooks ran under a Windows project path); the Python logic is generally cross-platform.
- Python and `uv` available, **or** a working Python virtual environment with `pip`.
- Enough RAM and disk capacity to read a 70K-complaint Parquet file and load multiple sparse matrices. Hardware requirements were **not benchmarked**; do not assume a specific minimum.
- Internet access for the **initial download** of NHTSA ZIP archives and Python packages. The already-built dashboard can run locally afterward.

**Run all terminal commands from the repository root**, the folder containing `notebooks/`, `data/`, and (once created) `app/`.

### 5.2 Check `uv` and project configuration

From **PowerShell**:

```powershell
cd "path\to\text-web-mining-project"
uv --version
uv python list
```

Replace the example path with the actual location of your cloned or existing project folder.

If a `pyproject.toml` already exists:

```powershell
uv sync
```

This installs dependencies according to the project configuration (and `uv.lock`, if present). If there is no `pyproject.toml`, initialize a project **only once**:

```powershell
uv init
```

### 5.3 Install missing dependencies

For a newly prepared environment, install the packages used by the notebooks and app:

```powershell
uv add numpy pandas scipy scikit-learn matplotlib altair joblib pyarrow jupyterlab ipykernel streamlit
```

If these are already declared in `pyproject.toml`, prefer `uv sync` rather than repeatedly adding them. To install just the dashboard dependency in an existing configured project:

```powershell
uv add streamlit altair
```

Sanity-check imports:

```powershell
uv run python -c "import numpy, pandas, scipy, sklearn, matplotlib, altair, joblib, pyarrow, streamlit; print('Python dependencies OK')"
```

**Why `uv`?** During Notebook 02, the project virtual environment reported `No module named pip` when a `%pip install` cell was attempted. Subsequent notebook processing still worked. With a `uv` project, `uv add` or `uv sync` avoids depending on a separately installed `pip` inside that environment.

If you cannot use a `uv` project, a standard fallback is:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install numpy pandas scipy scikit-learn matplotlib altair joblib pyarrow jupyterlab ipykernel streamlit
python -m streamlit run app/streamlit_app.py
```

This fallback assumes `pip` is installed in the virtual environment. Do **not** run both installation approaches unnecessarily.

### 5.4 Launch Jupyter

```powershell
uv run jupyter lab
```

Open the notebooks from the `notebooks/` directory and run them **in numeric order**. You may also use VS Code's Jupyter extension, selecting the same project Python interpreter.

The supplied notebook code detects whether Jupyter was started from the repository root or from the `notebooks` directory. Notebook 09 additionally changes into the root before writing `app/` files.

### 5.5 First-time data generation vs restarting the dashboard

There are **two different workflows**:

**From raw source:** Download/process the NHTSA archives and run Notebooks **01 → 09** in order to generate the required data and model artifacts. Preserve the original V2 files before rerunning Notebook 09 because its `%%writefile` cells can overwrite `app/streamlit_app.py` and `app/core.py`. The source archives may change over time, so exact reproduction requires the same snapshot.

**With existing trained artifacts:** Do **not** rerun the notebooks each time. Install/sync dependencies, verify `app/`, `models/` and `data/results/` exist, then launch Streamlit directly.

---

## 6. Notebook-by-notebook walkthrough (01–09)

### Notebook 01 — Dataset inspection

**Purpose:** Understand the original NHTSA file before doing any transformations.

**What was done:**

1. Located the official NHTSA complaint archive and its `CMPL.txt` layout.
2. Downloaded/inspected `COMPLAINTS_RECEIVED_2025-2026.zip`.
3. Checked the ZIP contents and confirmed the contained tab-delimited file.
4. Verified the sample records have **51 fields**.
5. Identified the distinction between the raw record identifier `CMPLID` and potentially repeated complaint reference `ODINO`.
6. Identified free-text narratives, vehicle metadata, component labels, incident dates, crash/fire flags, and other important fields.

**Verified output:** `Schema verification passed!`, 51 fields, and the expected 2025–2026 archive contents.

**Key methodological decision:** Count **unique complaints**, not raw component rows.

### Notebook 02 — Full dataset audit, aggregation and sampling

**Purpose:** Build a clean, reproducible research sample rather than relying on an unexamined slice of the source file.

**What was done:**

1. Loaded both 2020–2024 and 2025–2026 NHTSA ZIP archives.
2. Applied vehicle-only and receipt-date filtering.
3. Processed records in chunks; used an intermediate SQLite audit database.
4. Aggregated repeated `ODINO` rows and collected multiple component labels per complaint.
5. Audited narrative lengths, date distributions, and source row counts.
6. Kept narratives with at least **20 words**.
7. Removed **2,706** normalized duplicate narratives.
8. Drew a deterministic **70,000-complaint sample** with seed **42**.
9. Exported the 17-column Parquet research dataset.

**Verified findings:** 629,231 raw rows; 620,604 vehicle rows; 431,199 unique vehicle complaints; 391,956 eligible complaints; 70,000 selected.

**Primary output:** `data/processed/vehicle_complaints_70k.parquet` (approximately **25.03 MB** in the executed audit).

**Reproducibility warning:** The seed makes the sample deterministic **only when the eligible input snapshot and filtering logic are unchanged**. NHTSA archives are updated, so rerunning months later may not recreate the exact same sample.

### Notebook 03 — Exploratory data analysis (EDA)

**Purpose:** Understand the structure and biases of the sampled complaints before applying NLP.

**Analyses implemented in the notebook sequence:**

- Missingness, narrative length, and distribution of words/characters.
- Complaint counts by receipt year.
- Manufacturer/make and component frequencies.
- Multi-label component analysis.
- Manufacturer–component cross-tabulations or heatmaps.
- Incident-related metadata such as crash and fire reporting.
- Tables and figures saved for subsequent reporting.

**Status:** EDA code and workflow were prepared; this README does **not** assert specific chart findings because the executed Notebook 03 export has not been inspected here.

**Interpretation rule:** Complaint frequencies in a selected sample are **not** manufacturer failure rates. There are no fleet-size, vehicles-on-road, mileage-exposure, or complaint-reporting denominators.

### Notebook 04 — Text preprocessing and quality validation

**Purpose:** Convert raw narratives into representations suitable for downstream algorithms while preserving important automotive expressions.

**What was implemented:**

1. First-pass rule-based masking of several potential identifiers such as URLs, email addresses, phone-like patterns, VIN-like strings, and other recognizable patterns.
2. Text normalization, whitespace cleanup, lowercasing, and contraction handling.
3. Preservation of critical **negation**, such as `not`, `no`, `never`, `cannot`.
4. Retention of technical expressions where possible, such as diagnostic codes (`p0300`) and `abs`.
5. Creation of `text_clean` for classification/retrieval and `text_topic` for exploratory topic analysis.
6. Automated data-quality checks and a prepared Parquet dataset for subsequent notebooks.

**Output:** `data/processed/vehicle_complaints_70k_prepared.parquet` (reported as **21 columns**).

**Reported quality checks:**

| Check | Result |
|---|---:|
| Main automated validation checks | **8 of 8 passed** |
| Empty `text_clean` values | **0** |
| Empty `text_topic` values | **0** |
| Topic texts shorter than five tokens | **0** |
| Duplicate `text_clean` values | **11** |
| Duplicate `text_topic` values | **85** |
| Missing `component_labels` values | **1** |

A previous assertion that all component metadata were non-null was corrected: the **column existed**, but **one complaint had a missing label**. Supervised workflows must account for that row.

**Privacy warning:** This is **first-pass redaction**, not certified anonymization. Names, dates, locations, or distinctive identifying details may still appear. Do not publish text fields or expose them in a public app without a separate privacy audit.

### Notebook 05 — TF-IDF and exploratory text mining

**Purpose:** Represent the narratives numerically and investigate words and phrases associated with different complaints.

**Work covered:**

- Count-based unigram analysis.
- Document frequency and term prevalence.
- Bigram and trigram exploration.
- TF-IDF vectorization with sparse matrices.
- Comparison of terms across official NHTSA component labels.
- Prototype cosine-similarity retrieval and term-weight visualization.
- Export of the vectorizer, matrix, row-ID mapping, and analytical tables.

**Expected / downstream-confirmed artifacts:**

```text
models/tfidf/tfidf_unigrams.npz
models/tfidf/tfidf_unigram_vectorizer.joblib
models/tfidf/tfidf_row_mapping.parquet
```

The subsequent executed NMF notebook successfully loaded these artifacts and confirmed that the matrix had **70,000 rows and 9,455 TF-IDF features** with complaint IDs aligned.

**Status:** Notebook 05 was reported as finished, and its key artifacts were consumed successfully by Notebook 06, but its full executed report has not been independently audited for every finding.

### Notebook 06 — NMF topic modeling

**Purpose:** Discover recurring language themes without using official component labels to train the topic model.

**What was done:**

1. Loaded the Notebook 05 sparse TF-IDF matrix and verified the complaint-ID row mapping.
2. Compared **8, 12, and 16 topics** using an **8,000-document training / 2,000-document validation** tuning split.
3. Evaluated relative reconstruction error, topic keyword diversity, average topic cosine similarity, and convergence warnings.
4. Provisionally selected **12 topics**.
5. Trained NMF on **all 70,000 complaints**.
6. Extracted topic-term keywords and relative per-complaint topic weights.
7. Assigned a dominant topic to every complaint.
8. Plotted topic distribution, topic shares by receipt year, and post-hoc NHTSA component–topic associations.
9. Selected representative complaint IDs and metadata without publishing unreviewed narratives.
10. Investigated unusually rapid growth of Topic 07 using an administrative-vocabulary sensitivity analysis.

**Verified model comparison:**

| Number of topics | Validation reconstruction error ↓ | Topic diversity ↑ | Mean topic similarity ↓ |
|---:|---:|---:|---:|
| 8 | 0.9479 | 0.8750 | 0.1368 |
| **12** | **0.9423** | **0.8917** | **0.0968** |
| 16 | 0.9369 | 0.8625 | 0.0768 |

The final 12-topic model finished in **83 iterations**, had **no convergence warning**, and produced document-topic weights of shape **(70,000, 12)** and a topic-term matrix of shape **(12, 9,455)**.

**Provisional topic interpretations** (not independently validated mechanical fault categories):

| Topic | Provisional interpretation | Dominant complaints |
|---|---|---:|
| 01 | Formal complaint / failure wording | 8,568 |
| 02 | General driving problems | 7,605 |
| 03 | Recall parts and repair availability | 3,802 |
| 04 | Engine, oil, warning-light issues | 6,406 |
| 05 | Steering and power-assist issues | 5,004 |
| 06 | Recall, dealership and repair concerns | 10,537 |
| 07 | Safety and administrative reporting language | 7,447 |
| 08 | Transmission and shifting | 4,008 |
| 09 | Braking and ABS | 4,398 |
| 10 | Starting, battery and restarting | 5,198 |
| 11 | Doors, locks and openings | 2,758 |
| 12 | Air bags, seats and restraints | 4,269 |

**Important Topic 07 finding:** Its share increased from **3.14% in 2020** to **23.35% in 2026** within the sample. Reports containing the selected terms `freedom`, `pursuant`, or `redacted` became more frequent, but only **26.53%** of Topic 07 documents had at least one of these markers. Excluding marker-containing documents *without retraining NMF* reduced Topic 07 to **2.63% in 2020** and **18.47% in 2026**. This supports **possible reporting-language effects**, but does **not explain the trend completely**, establish causality, or establish increased real-world vehicle danger.

**Primary artifacts:**

```text
models/nmf/nmf_topic_model.joblib
data/results/nmf/document_topic_assignments.parquet
data/results/nmf/document_topic_weights.parquet
data/results/nmf/topic_summary.csv
data/results/nmf/topic_word_weights.csv
data/results/nmf/topic_distribution.csv
data/results/nmf/component_topic_associations.csv
data/results/nmf/nmf_metadata.json
```

**Status:** Executed and reviewed. Keep this model as the **baseline topic experiment**; treat `SELECTED_K = 12` and the names above as provisional until a more extensive interpretability review.

### Notebook 07 — Supervised multi-label component classification

**Purpose:** Predict selected NHTSA component categories from a complaint narrative.

**What was done:**

1. Loaded `text_clean` and parsed pipe-delimited component labels.
2. Built a **group-aware train/validation/test split** using identical `text_topic` values to keep exact text duplicates together.
3. Selected **ten frequent component categories from the training partition only**, excluding the catch-all `UNKNOWN OR OTHER` from the target list.
4. Included complaints with **none** of the ten selected categories, rather than force-assigning a label.
5. Fitted a **new** unigram/bigram TF-IDF vocabulary on **training documents only** (not the all-corpus vectorizer from Notebook 05).
6. Trained a baseline that always predicts the most common training component (`ENGINE`).
7. Trained **One-vs-Rest Logistic Regression** with balanced class weights.
8. Tuned a separate decision threshold for each target label using **validation data only**.
9. Evaluated the final model on the previously held-out test partition.
10. Analyzed per-label precision, recall, F1, false positives/negatives, feature coefficients, and synthetic examples.
11. Saved models, thresholds, split membership, evaluation tables, and predictions.
12. Added a later diagnostic separating complaints with at least one supported target label from complaints outside all ten supported labels.

**Exact partitions (verified):**

| Partition | Complaints |
|---|---:|
| Train | **48,992** |
| Validation | **10,502** |
| Test | **10,506** |
| **Total** | **70,000** |

**Target labels (verified):**

1. `ENGINE`
2. `ELECTRICAL SYSTEM`
3. `POWER TRAIN`
4. `STEERING`
5. `SERVICE BRAKES`
6. `FUEL/PROPULSION SYSTEM`
7. `AIR BAGS`
8. `STRUCTURE:BODY`
9. `VEHICLE SPEED CONTROL`
10. `SUSPENSION`

The classifier used **50,000 TF-IDF features**.

**Held-out test performance (verified):**

| Metric | Frequency baseline | Tuned Logistic Regression |
|---|---:|---:|
| Micro-precision | 0.2155 | **0.6589** |
| Micro-recall | 0.2209 | **0.7135** |
| Micro-F1 | 0.2182 | **0.6851** |
| Macro-F1 | 0.0355 | **0.6613** |
| Exact-match accuracy | 0.1229 | **0.5500** |
| Hamming loss ↓ | 0.1544 | **0.0640** |

Validation Micro-F1 changed from **0.6638** at a default 0.5 threshold to **0.6858** using per-label tuned thresholds. Validation Macro-F1 improved from **0.6450** to **0.6667**.

**Per-label F1 on the held-out test set:**

| Component | F1 |
|---|---:|
| AIR BAGS | **0.8481** |
| STEERING | **0.8152** |
| ENGINE | 0.7391 |
| SERVICE BRAKES | 0.7166 |
| SUSPENSION | 0.6819 |
| POWER TRAIN | 0.6786 |
| ELECTRICAL SYSTEM | 0.6564 |
| FUEL/PROPULSION SYSTEM | 0.5810 |
| STRUCTURE:BODY | 0.5155 |
| VEHICLE SPEED CONTROL | **0.3809** |

**Additional reported diagnostic (Cell 19):**

| Diagnostic | Result |
|---|---:|
| Test complaints with at least one selected label | 7,737 |
| Test complaints with none of the selected labels | 2,769 |
| Exact match across all test complaints | 54.9971% |
| Exact match among complaints with selected labels | **53.0955%** |
| Correct empty-label prediction among zero-target complaints | **60.3106%** |
| At least one true label recovered when a target exists | **84.4513%** |

This last figure is **not the same thing as recall**: a complaint with several correct labels counts if the model recovers at least one.

**Primary artifacts:**

```text
models/classification/component_classifier.joblib
models/classification/classification_tfidf.joblib
models/classification/component_thresholds.npy
data/results/classification/classification_metadata.json
data/results/classification/per_label_metrics.csv
data/results/classification/test_evaluation.csv
data/results/classification/threshold_selection.csv
data/results/classification/split_mapping.parquet
data/results/classification/test_predictions.parquet
```

The executed export reported **15 analytical tables, 6 figures**, and successfully saved the trained classifier, vectorizer, and thresholds. The optional additional diagnostic should be saved to `data/results/classification/additional_test_diagnostics.csv` if that export cell was run.

**Caveats:** The ten-label target is intentionally restricted. Classifier scores are **not calibrated defect probabilities**, and some learned terms are direct component names (e.g., `engine`), so good categorization performance is not evidence of deep mechanical understanding.

### Notebook 08 — Similarity search and retrieval evaluation

**Purpose:** Given a complaint description, retrieve historical complaints ranked by textual similarity.

**Implemented retrieval workflow; notebook execution and exported metric values not independently inspected here:**

1. Reuse Notebook 07's saved split mapping.
2. Build a **training-only retrieval index** for unbiased comparisons.
3. Compare **binary Bag-of-Words cosine** with **TF-IDF cosine**.
4. Retrieve top-K results using sparse matrix–vector multiplication, rather than constructing a full 70K × 70K similarity matrix.
5. Define an automatic relevance **proxy**: two complaints share at least one specific NHTSA component label, excluding `UNKNOWN OR OTHER`.
6. Select reproducible validation and test query subsets.
7. Compare methods with Precision@10, Recall@10, Recall@50, Hit@10, MRR@10, AP@10, and NDCG@10.
8. Use validation AP@10 to choose a method; report held-out test results separately.
9. Prepare a **manual relevance annotation template**, rating query–result pairs from 0 to 2.
10. Build a separate **full-70K deployment index** and add make, model, and model-year filters.
11. Export indexes, metadata, figures, and evaluation summaries.

**Manual relevance scale:**

- `0`: different problem / not relevant.
- `1`: same broad system but different failure symptoms.
- `2`: similar symptoms and failure circumstances.

The automatic proxy cannot establish whether two reports involve the same specific failure. The manually judged results were **not provided**, so no human-judged retrieval quality scores are claimed here. The local app is reported to retrieve records, but that is not a substitute for inspection of held-out metrics.

**Required dashboard artifacts after executing Notebook 08:**

```text
models/retrieval/retrieval_full_tfidf.joblib
models/retrieval/retrieval_full_matrix.npz
models/retrieval/retrieval_full_row_mapping.parquet
```

**Important distinction:** The evaluation indexes contain **training complaints only**, but the deployment index is built over **all 70,000 records**. Evaluation scores from the former cannot automatically be attributed to the latter. The locally reported V2 Streamlit search uses the full-corpus TF-IDF index; its quality must be assessed separately from the held-out evaluation index.

### Notebook 09 — Streamlit dashboard integration

**Purpose:** Assemble the dataset summaries and trained components into a navigable local Python web application.

**Notebook 09 integration workflow and later V2 upgrades:**

1. Check the prepared dataset, NMF artifacts, classifier artifacts, and Notebook 08 retrieval index.
2. Verify that complaint IDs align with the retrieval matrix row ordering.
3. Generate aggregated manufacturer, component, and receipt-year tables.
4. Write `app/core.py` from a notebook cell using `%%writefile`.
5. Write `app/streamlit_app.py` from another `%%writefile` cell.
6. Compile the Python app modules using `py_compile`.
7. Run synthetic-text classifier and retrieval smoke tests.
8. Export `data/results/dashboard/integration_report.json`.
9. Install Streamlit and launch the app in a local browser.
10. Manually verify each page and feature (see [Testing](#10-testing-and-validation)).

**Expected dashboard summary files:**

```text
data/results/dashboard/manufacturer_counts.csv
data/results/dashboard/component_counts.csv
data/results/dashboard/year_counts.csv
data/results/dashboard/integration_report.json
```

**Important:** Notebook 09's `%%writefile` cells generate the original `app/core.py` and `app/streamlit_app.py`. **Rerunning them after making V2 modifications can overwrite the current dashboard.** Back up those files first, or run only the data/artifact cells you need. V2 additions (`analytics_v2.py`, `research_pages_v2.py`, `retrieval_v2.py`, and optionally `research_evaluation_v2.py`) are standalone source files created during the dashboard revamp.

The developer reports the V2 Overview, Complaint Explorer, Topic Explorer, Classifier and enhanced Search pages working locally. This README does not claim an independently inspected Phase 4 installation or deployment.

---

## 7. Measured findings

These are the most important findings that can be defended from the executed exports and reported diagnostic outputs.

| Finding | Evidence | Interpretation |
|---|---|---|
| 70,000-complaint research sample | Notebook 02 audit | Reproducible sample from the selected archive snapshot, after filtering and deduplication |
| 8/8 core preprocessing checks passed | Reported Notebook 04 results | Validated basic consistency, not complete anonymity |
| NMF successfully learned 12 topics | Executed Notebook 06 | Useful latent lexical themes; names remain provisional |
| NMF Topic 07 shows reporting-language contamination risk | Topic 07 marker analysis and sensitivity check | Changes in reporting style may influence time trends |
| Multi-label classifier test Micro-F1 = 0.6851 | Executed Notebook 07 | Clear improvement over a fixed majority-label baseline |
| Multi-label classifier test Macro-F1 = 0.6613 | Executed Notebook 07 | Performance varies materially by component |
| AIR BAGS and STEERING have strongest F1 of selected targets | Executed Notebook 07 | More easily distinguished in this setup |
| VEHICLE SPEED CONTROL F1 = 0.3809 | Executed Notebook 07 | Main target-specific weakness |
| Similarity retrieval quality | **Held-out scores not provided for review** | Working UI does not establish retrieval precision; manual relevance evaluation is still needed |
| Streamlit Dashboard V2 | **User-reported local functionality (Phases 1–3)** | Interactive pages operate locally; no independent benchmark or public deployment claimed |

### How to explain this to a professor

Our project demonstrates three distinct tasks: **descriptive text analytics**, **unsupervised topic discovery**, and **supervised component-label prediction**, with an implemented **similarity-search and local Streamlit Dashboard V2 integration layer**. For classification, the evaluation uses held-out examples and training-only TF-IDF features, reducing optimistic bias. For topic modeling, the administrative-language investigation shows why model interpretability and methodological caution matter. The research does **not** establish which manufacturer is safest or which vehicle has the highest real-world defect rate.

---

## 8. Run the Streamlit dashboard

### 8.1 Start quickly when artifacts already exist

Open **PowerShell in the repository root** (the folder containing `app/`, `notebooks/` and `pyproject.toml`):

```powershell
uv sync
uv run python -m streamlit run app/streamlit_app.py
```

Streamlit normally serves the app at **http://localhost:8501**. The local server is available only while the terminal process is running. Press **Ctrl+C** to stop it.

If the existing `pyproject.toml` lacks the V2 dependencies:

```powershell
uv add streamlit altair
uv run python -m streamlit run app/streamlit_app.py
```

With an activated conventional Python environment, use `python -m streamlit run app/streamlit_app.py` instead. **Do not execute the Streamlit script directly with `python app/streamlit_app.py`**; Streamlit must initialize its app runtime.

### 8.2 Required application source and generated artifacts

For the V2 application as designed, verify the following **source modules**:

```text
app/streamlit_app.py
app/core.py
app/analytics_v2.py
app/research_pages_v2.py
app/retrieval_v2.py
app/research_evaluation_v2.py  # only when Phase 4 is integrated
```

Verify these **generated datasets and model files**:

```text
data/processed/vehicle_complaints_70k_prepared.parquet
data/results/dashboard/manufacturer_counts.csv
data/results/dashboard/component_counts.csv
data/results/dashboard/year_counts.csv
data/results/nmf/document_topic_assignments.parquet
data/results/nmf/topic_summary.csv
data/results/classification/classification_metadata.json
data/results/classification/per_label_metrics.csv
models/classification/component_classifier.joblib
models/classification/classification_tfidf.joblib
models/classification/component_thresholds.npy
models/retrieval/retrieval_full_tfidf.joblib
models/retrieval/retrieval_full_matrix.npz
models/retrieval/retrieval_full_row_mapping.parquet
```

All of these artifacts are **ignored by Git** by default. When sharing the repository, regenerate them by running the notebooks or provision a trusted local copy. Do not commit raw complaints or unreviewed narrative text to make the app easier to install.

Check file availability in PowerShell:

```powershell
$required = @(
  'app/streamlit_app.py',
  'app/core.py',
  'app/analytics_v2.py',
  'app/research_pages_v2.py',
  'app/retrieval_v2.py',
  'data/processed/vehicle_complaints_70k_prepared.parquet',
  'data/results/nmf/document_topic_assignments.parquet',
  'data/results/nmf/topic_summary.csv',
  'data/results/classification/classification_metadata.json',
  'data/results/classification/per_label_metrics.csv',
  'models/classification/component_classifier.joblib',
  'models/classification/classification_tfidf.joblib',
  'models/classification/component_thresholds.npy',
  'models/retrieval/retrieval_full_tfidf.joblib',
  'models/retrieval/retrieval_full_matrix.npz',
  'models/retrieval/retrieval_full_row_mapping.parquet'
)
$required | ForEach-Object {
  if (Test-Path $_) { "OK      $_" }
  else { "MISSING $_" }
}
```

If Phase 4 is installed, also verify `app/research_evaluation_v2.py` and any optional results CSVs used by it.

### 8.3 First-time setup from the public NHTSA data

1. Obtain the 2020–2024 and 2025–2026 NHTSA complaint archives from the official links in [Section 2](#2-dataset-official-source-and-scope). Check the expected source paths in Notebook 01; do not assume the downloaded archive snapshot is byte-identical to the original November 2026 project snapshot.
2. Install the dependencies and launch Jupyter: `uv sync` followed by `uv run jupyter lab`. Use `uv add ...` as shown in Section 5 only if the project manifest is missing dependencies.
3. Execute **Notebooks 01–08 in order**. Check that Notebook 02 produces 70,000 unique complaints, Notebook 06 produces a 12-topic model, Notebook 07 produces classification artifacts, and Notebook 08 exports the full retrieval vectorizer/matrix/mapping.
4. Run Notebook 09's **data aggregation and integrity-check cells** to generate the dashboard summary CSVs. If V2 application code already exists, **do not blindly rerun its `%%writefile app/streamlit_app.py` or `%%writefile app/core.py` cells**; they contain the initial prototype and can overwrite your updated source.
5. Verify the application source modules and launch Streamlit as shown above. New environments cannot run the dashboard with Git-tracked files alone because `.gitignore` deliberately excludes the generated artifacts.

**Important:** Notebook 08 evaluation uses a **training-only index**; its full-70K deployment index is a separate object. Any reported Precision@10, AP@10 or NDCG@10 should be attributed to the evaluated index and query split, **not** automatically to deployment search.

### 8.4 Normal restart and source updates

After the environment and artifacts have been generated, future restarts require only:

```powershell
uv run python -m streamlit run app/streamlit_app.py
```

You do **not** need to retrain TF-IDF, NMF or Logistic Regression every time. If you rerun Notebook 06, preserve your existing NMF files first and re-check the provisional topic-name mapping; if its topic order changes, displayed topic names may no longer be accurate.

### 8.5 Running from VS Code

Open the repository root in VS Code, select the `.venv` Python interpreter, launch a PowerShell terminal, and run the Streamlit command above. Jupyter notebooks should use the **same environment** so they can load compatible versions of scikit-learn and the saved model files.

---

## 9. Dashboard V2 pages and expected behavior

The V2 redesign is organized into **six navigation destinations**. The final Research & Evaluation page depends on the Phase 4 integration being present in your checkout.

### 9.1 Dataset Overview

Interactive filters for **manufacturer, model, receipt year and component**, with linked complaint counts, manufacturer/component bar charts, a year chart, manufacturer × component heatmap, and component co-occurrence. Selected counts are from the **70K research sample**, not manufacturer reliability or exposure-adjusted failure rates. Only report crash/fire counts as *reported fields*.

### 9.2 Complaint Explorer

Search and filter indexed complaint **metadata** by make, model, years, component and optional reported crash/fire flags. Select a row to view its metadata, or download filtered metadata as CSV. The table may show only the first 1,000 sorted results for performance; the count and export reflect the full filtered selection. **Do not publish unreviewed raw narratives.**

### 9.3 Topic Explorer

Inspect 12 NMF topics with provisional descriptive names, dominant-topic distribution, top terms, receipt-year shares and Topic 07's reporting-language warning. Topic-similarity heatmaps and topic–component associations depend on the actual exported CSV schemas; an unavailable optional file should display a transparent message, not made-up values. Topic IDs can change after retraining.

### 9.4 Component Classifier

Choose a synthetic example or enter a short description without personal information. The model uses a **training-fitted 50,000-feature TF-IDF vectorizer**, ten One-vs-Rest Logistic Regression classifiers and learned per-component thresholds. The page displays predicted labels, bar-chart scores, threshold markers and held-out per-label F1. **Model scores are not calibrated probabilities of a vehicle defect.** A button passes the input text to Similar Complaints via Streamlit session state.

### 9.5 Similar Complaints

Search historical reports using normalized TF-IDF cosine similarity. Available controls include make, dependent model, model-year range, **complaint receipt-year range**, recorded component category and top-K count. Results provide ranked complaint metadata, similarity scores, downloadable metadata CSV and an explanation of **which shared TF-IDF terms contributed to cosine similarity**. These explanations describe mathematical feature contributions, **not actual causes or verified identical failures**. The full original complaint narrative is intentionally hidden until privacy review.

### 9.6 Research & Evaluation (Phase 4)

If `research_evaluation_v2.py` has been integrated into the app, the page organizes the research pipeline, NMF model selection and sensitivity, supervised classification evaluations, retrieval validation/test metrics, optional manual relevance judgments and reproducibility/artifact checks. Missing optional CSV exports should be labeled **unavailable or pending**; they must not be replaced with fabricated scores. Verify this route before claiming the final six-page build is complete.

---

## 10. Testing and validation

### 10.1 Notebook-level validation

| Notebook | Main check |
|---|---|
| 01 | 51-field source schema and archive contents |
| 02 | Aggregation and 70K unique-ID sample consistency |
| 04 | Nonempty cleaned/topic texts, preserved negation and technical tokens |
| 05 | TF-IDF sparse shape and complaint row-ID mapping |
| 06 | Valid NMF matrices, convergence, 12-topic assignments |
| 07 | Group-disjoint partitions, training-only TF-IDF, saved vectorizer/threshold integrity |
| 08 | Retrieval matrix/vectorizer feature alignment and complaint-ID mapping |
| 09 | App module syntax checks and synthetic classifier/search smoke tests |

### 10.2 Dashboard V2 acceptance checklist

Check the **running** application manually:

- [ ] Streamlit launches and navigation works without exceptions.
- [ ] Overview make/model/year/component filters update charts, heatmap and KPI counts.
- [ ] Complaint Explorer selects metadata rows, handles empty filters, and exports filtered **metadata only**.
- [ ] Topic Explorer displays twelve topics, correct provisional terms, and Topic 07 caution.
- [ ] If topic-similarity/component-association CSVs exist, their charts match the exported schema.
- [ ] Classifier recognizes synthetic engine/steering/brake examples and displays thresholds for ten labels.
- [ ] Classification-to-search navigation carries the exact entered text through session state.
- [ ] Similar Complaints returns ranked metadata, supports manufacturer/model/receipt-year filters and displays actual shared-feature contributions.
- [ ] Search handles empty or out-of-vocabulary text and zero-results cases safely.
- [ ] The full retrieval matrix and row mapping use identical positional complaint IDs.
- [ ] Research & Evaluation page loads real CSV metrics if the Phase 4 module is integrated; missing scores are visibly marked pending.
- [ ] Raw complaint narratives and identifying free text are not exposed by the public-facing interface.
- [ ] The Streamlit process can be stopped and restarted without rerunning the notebooks.

A successful `py_compile` or smoke test is **not proof of end-to-end browser validation**. Record browser acceptance separately from model evaluation.

### 10.3 Simple CLI validation

From the repository root, after generating `app/*.py`:

```powershell
uv run python -m compileall -q app
```

To inspect Parquet metadata without displaying narrative text:

```powershell
uv run python -c "import pandas as pd; p='data/processed/vehicle_complaints_70k_prepared.parquet'; d=pd.read_parquet(p, columns=['complaint_id']); print('rows:',len(d),'unique IDs:',d.complaint_id.nunique())"
```

Expected: **70,000 rows and 70,000 unique complaint IDs** if you use the same prepared research snapshot.

---

## 11. Troubleshooting

### `FileNotFoundError: app/streamlit_app.py`

**Cause:** Notebook 09's `%%writefile` cells were not executed, were executed in a different directory, or the app source files were not copied into the repository.

**Fix:** Run the cells creating `app/core.py` and `app/streamlit_app.py` while the working directory is the project root. Verify with `Test-Path app/streamlit_app.py`.

### Missing `retrieval_full_matrix.npz` or retrieval vectorizer

**Cause:** Notebook 08 has not produced the full-corpus deployment index or the model files were moved.

**Fix:** Run Notebook 08's full-corpus index export and validate its mapping. **Do not replace it with Notebook 05's matrix**: the fitted vocabularies, corpus ordering, and intended use may differ.

### `ModuleNotFoundError: No module named 'streamlit'`

**Fix:** In the same `uv` project, run `uv add streamlit` (or `uv sync` if it is already declared). Launch with `uv run python -m streamlit run app/streamlit_app.py`.

### `No module named pip` when running notebook `%pip install`

**Cause:** The development virtual environment may not contain `pip`.

**Fix:** Use `uv add <package>` for a project-managed environment or `uv pip install --python .venv/Scripts/python.exe <package>` on Windows when direct environment installation is needed. Then restart the Jupyter kernel if imports have already been loaded. Do not assume all existing environment packages were missing because one `%pip` cell failed.

### TF-IDF feature dimension mismatch

**Cause:** Loaded a vectorizer from one notebook and a matrix/classifier from another.

**Fix:** Match each saved artifact pair:

- Notebook 05 TF-IDF vectorizer ↔ Notebook 05 TF-IDF matrix (9,455 features in the NMF experiment).
- Notebook 07 classification TF-IDF ↔ Notebook 07 classifier (50,000 features in the verified experiment).
- Notebook 08 full retrieval vectorizer ↔ Notebook 08 full retrieval matrix (exact width must be checked, not guessed).

Never train or refit a vectorizer at dashboard runtime and combine it with an older model.

### Complaint IDs don't match the retrieval matrix

**Cause:** A Parquet frame was re-sorted, filtered, or saved in another row order.

**Fix:** Use `retrieval_full_row_mapping.parquet` saved with the matrix. The row at position `i` in the matrix must refer to the complaint at position `i` in its mapping. Raise an error on mismatch; never assume order.

### Model prediction returns no supported component

This can be a valid outcome: some complaints are outside the ten supported target categories, and thresholded multi-label prediction allows an empty set. Also check whether the text has in-vocabulary tokens and whether inference preprocessing matches the training pipeline.

### Search returns no results

Possible reasons: no positive lexical overlap, overly restrictive make/model/year filters, or preprocessing/vocabulary mismatch. Relax filters or try a more descriptive synthetic query. A zero-result response is not proof that NHTSA has no reports on that issue.

### Dashboard opens but shows an unexpected number of topics/manufacturers

Verify that the app is reading the intended `data/results/` directory and latest saved results. **Do not equate manufacturer names in the source audit with vehicle-make values in the dashboard**; those can be different fields and have different distinct counts.

### Model-year slider behaves strangely

The original NHTSA schema uses **9999** for an unknown/inapplicable model year. If this value survives in the deployment metadata, the model-year slider can extend to 9999. For a production-quality UI, filter out unknown/sentinel years when establishing the slider limits and keep a separate option for unknown years. Do not silently mislabel 9999 as a real production model year.

### Unsafe loading / untrusted `joblib` files

`joblib.load()` uses pickle-compatible deserialization and can execute code from untrusted artifacts. **Load only model files generated by your own project in a trusted environment.**

---

## 12. Research limitations and responsible use

1. **Self-reported complaints, not verified defects.** NHTSA receives complaints that may motivate investigation; the complaint itself does not prove the reported defect or its cause.
2. **No exposure denominators.** The project lacks reliable fleet size, registration, mileage, age distribution, and reporting-propensity denominators. **Do not rank manufacturer safety or reliability from complaint counts**.
3. **Sampling and filtering bias.** Restricting to narratives with 20+ words and removing normalized duplicates creates a research-ready dataset, but changes which reports are represented.
4. **Historical snapshots are mutable.** NHTSA updates archives and, in documented cases, underlying flat-file values may change. Exact replication needs the original archive snapshot and code/version manifests.
5. **Partial final year.** Data covers 2026 only through the configured snapshot cutoff; raw counts and topic shares do not demonstrate changes in defect incidence.
6. **Multi-label ambiguity.** The same report may carry several component labels; official labels may be incomplete, overlapping, or influenced by terms mentioned in the narrative.
7. **Exact-match split is not perfect leakage prevention.** Grouping identical `text_topic` values reduces exact duplicate cross-split leakage but does not catch every paraphrased or templated near-duplicate.
8. **NMF learns writing patterns too.** Topic 07 analysis explicitly shows why standard complaint language must be investigated before labeling topics as mechanical failure clusters.
9. **Limited classification scope.** The supervised model predicts ten selected labels, not every NHTSA component category. Its scores are not calibrated probabilities and should not be used as safety advice.
10. **Weak retrieval relevance proxy.** Shared components establish broad relatedness, not that complaints describe the same failure. Manual judgments are needed to support stronger retrieval claims.
11. **Privacy not fully established.** First-pass text masking does not guarantee anonymity. Don't publish unreviewed complaint narratives, identifying details, or raw text search outputs. A public deployment also needs input handling, access restrictions, and privacy review.
12. **Research prototype, not consumer guidance.** The app must not be used to determine whether a vehicle is safe to operate or to replace qualified mechanical inspection.

---

## 13. Reproducibility, artifact management, and sharing

### 13.1 What to preserve

For a reproducible submission, retain:

- Each notebook source (`.ipynb`), not just its HTML export.
- A dependency manifest (`pyproject.toml` and, ideally, `uv.lock`).
- The exact archived NHTSA downloads or their checksums and download dates, subject to acceptable storage/privacy policy.
- The data sampling seed (`42`), filtering logic, and source audit manifest.
- Generated model/vectorizer artifacts and the **matching row mappings**.
- Evaluation CSV tables and plots for NMF, classification, and retrieval.
- The manual-relevance annotation rubric and completed, privacy-safe judgments (once available).
- The app source under `app/` and proof that the dashboard runs.

### 13.2 What `.gitignore` excludes and why

The included project-specific **`.gitignore`** excludes Python virtual environments/caches, notebook HTML/PDF exports, `.env` files and Streamlit secrets, raw and processed complaint data, all generated `data/results/` exports, `models/` binaries/sparse matrices, and old local dashboard backup files. The policy is conservative because raw narratives and some complaint-level artifacts may contain identifying details, and model matrices can be large.

**Commit:** `README.md`, `.gitignore`, `.streamlit/config.toml` (if used), `pyproject.toml`, `uv.lock`, `notebooks/*.ipynb`, `app/*.py` (excluding deliberately ignored backups), and non-sensitive tests/source configuration.

**Do not assume `gitignore` deletes files or untracks previously committed files.** If any large or private directory was already tracked, review the consequences first, then untrack it without deleting local copies:

```powershell
git rm -r --cached -- data/raw data/processed data/results models
```

Only run that command for paths that are actually tracked. Afterward, inspect `git status` and commit the index changes. If sensitive material was pushed previously, removing it from the current commit does **not** erase it from Git history; consider repository-history cleanup and credential rotation as appropriate.

**Warning:** With this `.gitignore`, a public clone contains the notebook and dashboard **source**, but **not** the trained models or data needed to run it. Regenerate those locally or supply them through an authorized, separately managed artifact distribution. Avoid simply forcing private data or unreviewed narratives into Git.

### 13.3 Running the app elsewhere

To move the dashboard to another machine, you need **both** the Python source and all required model/data artifacts. Copying only `app/streamlit_app.py` is insufficient. Run `uv sync` in the destination environment, verify paths, then start Streamlit.

**Public hosting is not covered as a completed step.** Hosting requires a separate review of artifact distribution, input handling, narrative privacy, resource requirements, and platform access rules.

---

## 14. Final verification and remaining work

The major V2 dashboard improvements are reported working locally through Phase 3. The following are **quality, reproducibility and publication checks**, not a request to add new ML models:

- [ ] Verify whether Phase 4 `app/research_evaluation_v2.py` is installed and its sixth navigation page opens successfully.
- [ ] Inspect Notebook 08's actual validation/test retrieval metrics (Precision@10, MRR@10, AP@10, NDCG@10) before quoting them publicly.
- [ ] Complete optional human relevance judgments from Notebook 08; do not substitute component-overlap proxy metrics for human relevance.
- [ ] Check the schema and existence of optional `model_comparison.csv`, Topic 07 sensitivity, classification comparison, threshold and retrieval result exports; map true file names to dashboard loaders without inventing data.
- [ ] Validate preprocessing parity between Notebook 04 and the inference normalization in `app/core.py`, including negation and technical diagnostic tokens.
- [ ] Detect and handle NHTSA model-year sentinels such as `9999` in sliders and plots.
- [ ] Remove unreachable original page code from `app/streamlit_app.py` **only after** the V2 routes have passed browser acceptance tests.
- [ ] Add automated unit/integration tests for empty inputs, classifier dimensions, row mappings and search filters.
- [ ] Review privacy before exposing any historical narratives or hosting the app publicly.
- [ ] Commit the dependency lockfile and prepare a reproducible professor-facing demo or final report.

The present file documents known experimental results and **user-reported local dashboard behavior**, without claiming that unreviewed outputs, manual relevance annotation or public hosting are finished.

---

## 15. References and data attribution

### Primary dataset

**National Highway Traffic Safety Administration (NHTSA), Office of Defects Investigation (ODI).** *Consumer Complaints / NHTSA Datasets and APIs.* U.S. Department of Transportation.  
https://www.nhtsa.gov/nhtsa-datasets-and-apis

**NHTSA.** *Consumer Complaints File Layout (`CMPL.txt`).*  
https://static.nhtsa.gov/odi/ffdd/cmpl/CMPL.txt

**NHTSA source archives analyzed:**

- https://static.nhtsa.gov/odi/ffdd/cmpl/COMPLAINTS_RECEIVED_2020-2024.zip
- https://static.nhtsa.gov/odi/ffdd/cmpl/COMPLAINTS_RECEIVED_2025-2026.zip

### Framework and tooling documentation

- **uv:** https://docs.astral.sh/uv/
- **Streamlit installation and runtime:** https://docs.streamlit.io/get-started/installation/command-line
- **Streamlit run-your-app instructions:** https://docs.streamlit.io/develop/concepts/architecture/run-your-app
- **scikit-learn documentation:** https://scikit-learn.org/stable/
- **pandas documentation:** https://pandas.pydata.org/docs/
- **SciPy documentation:** https://docs.scipy.org/doc/scipy/

### Suggested academic dataset citation

> National Highway Traffic Safety Administration (NHTSA). *Office of Defects Investigation Consumer Complaints Database*, 2020–2026 archives. U.S. Department of Transportation. Accessed during the November 2026 project work. Research authors aggregated component rows by complaint reference, filtered narratives, removed duplicates, and selected a reproducible 70,000-complaint sample.

---

## Quick-start summary

**If the artifacts and the app source are already generated:**

```powershell
# Start in the repository root
uv sync
uv run python -m streamlit run app/streamlit_app.py
```

Open the localhost URL printed by Streamlit (typically **http://localhost:8501**).

**If the app source or retrieval artifacts do not exist:** run the relevant notebooks to rebuild them, then restore and verify the V2 source modules. Do not let Notebook 09 overwrite the V2 dashboard when regenerating CSV outputs.

**Project status:** Validated data audit, NMF baseline and multi-label classifier; Dashboard V2 functionality reported locally through Phase 3; Phase 4 integration, held-out retrieval results and human relevance assessment require final verification.
