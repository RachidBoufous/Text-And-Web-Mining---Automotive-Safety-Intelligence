# Automotive Safety Intelligence

Explore 70,000 NHTSA vehicle complaints with six Streamlit pages: Dataset Overview, Complaint Explorer, Topic Explorer, Component Classifier, Similar Complaints, and Research & Evaluation. The dashboard reads saved artifacts. Launching it never fits a model.

## Run locally

Install uv and open a terminal in the cloned repository (the directory containing `uv.lock`). The project pins Python 3.12 in `.python-version`.

```powershell
uv sync --locked
uv run --locked python -m streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit. The repository includes all six application modules. A fresh clone also needs the artifacts below. If a page reports a missing file, restore that file from the same experiment or run its producing notebook in a separate build directory.

## Restore an existing experiment

Copy the following files from a trusted copy of the experiment, preserving their paths relative to the repository root. Keep each vectorizer, fitted model, thresholds, mapping and result tables from the same run.

| Feature | Directory | Required files |
|---|---|---|
| Overview and complaint explorer | `data/processed/` | `vehicle_complaints_70k_prepared.parquet` |
| Topic explorer | `data/results/nmf/` | `document_topic_assignments.parquet`, `topic_summary.csv` |
| Classifier and evaluation summaries | `data/results/classification/` | `classification_metadata.json`, `per_label_metrics.csv` |
| Classifier inference | `models/classification/` | `classification_tfidf.joblib`, `component_classifier.joblib`, `component_thresholds.npy` |
| Similar complaints | `models/retrieval/` | `retrieval_full_tfidf.joblib`, `retrieval_full_matrix.npz`, `retrieval_full_row_mapping.parquet` |

For the full set of research panels, also restore these tables under `data/results/`.

| Folder | Exports used by V2 |
|---|---|
| `nmf/` | `topic_similarity.csv`, `component_topic_associations.csv`, `model_comparison.csv`, `topic07_admin_sensitivity.csv` |
| `classification/` | `test_evaluation.csv`, `threshold_selection.csv`, `additional_test_diagnostics.csv` |
| `retrieval/` | `validation_retrieval_summary.csv`, `test_retrieval_summary.csv`, `human_relevance_summary.csv` (requires completed human judgments) |

V2 computes overview counts directly from prepared metadata. The legacy `data/results/dashboard/` CSVs, SQLite audit database and training-only retrieval index are unnecessary for serving the six pages.

## Generate artifacts from a fresh clone

Use a separate checkout when rebuilding experiments. Notebook 02 recreates its audit database, and later notebooks write fitted models and exports under their original names.

1. Run `uv sync --locked`. For an interactive notebook environment on the same Python environment, run `uv run --locked --with jupyterlab --with ipykernel jupyter lab` from the repository root. The notebook interface packages are additional tools outside the dashboard lock.
2. Open notebooks from `Notebooks/`. In each kernel, set the working directory to the repository root before running cells (for example, run `%cd ..` if `%pwd` ends in `Notebooks`). This matters for Notebook 01's relative paths and Notebook 02's case-sensitive folder check. Skip Notebook 02's introductory `%pip install` cell when using uv.
3. For an exact snapshot, place the two original NHTSA ZIP files in `data/raw/`. Notebook 02 also downloads missing archives. NHTSA updates these files, so newly downloaded inputs can produce different counts and fitted results. The local research inputs have these SHA-256 values.

| Archive | SHA-256 |
|---|---|
| `COMPLAINTS_RECEIVED_2020-2024.zip` | `0da6be969ebe1f9f17c95d4e63abe9bbd0eb2f488606b46a6cdebe7f050286d5` |
| `COMPLAINTS_RECEIVED_2025-2026.zip` | `861f31a7fb6f4312553a4c18a30e712c544ac070b8ea96e0dfb7d6a9073215a8` |

| Notebook | Stage and output |
|---|---|
| 01 | Inspect the complaint archive and schema. |
| 02 | Audit, deduplicate and sample complaints into `data/processed/vehicle_complaints_70k.parquet`. |
| 03 | Generate exploratory analysis tables and charts. |
| 04 | Generate the prepared Parquet dataset. |
| 05 | Fit exploratory TF-IDF and write the matrix and mapping used by 06. |
| 06 | Fit NMF and export assignments, topic summaries and the final Topic 07 sensitivity table. |
| 07 | Train and evaluate the multi-label classifier and save its thresholds, metadata and split mapping. |
| 08 | Evaluate retrieval and export the full-corpus index and ordered mapping. The manual annotation section accepts human ratings. Restore existing judgments or complete this section interactively to reproduce its summary. |
| 09 | Historical prototype and integration walkthrough. V2 runs from the committed Python modules. Skip the prototype writefile cells, which overwrite `app/core.py` and `app/streamlit_app.py`. |

For a rebuild, run 01 through 08 in order. With complete artifacts, go straight to the launch command. Load joblib artifacts only from a trusted source.

## Verify the dashboard

```powershell
# Unit tests on a source-only clone
uv run --locked python -m unittest discover -s tests -p test_core.py -v

# Full suite after restoring or generating artifacts
uv run --locked python -m unittest discover -s tests -v
```

The full suite compares ordered complaint IDs across the 70,000-row prepared data, topic assignments and retrieval mapping. It opens all six pages and submits both inference forms. Run the server separately to view the dashboard in a browser.

## Git and artifact storage

The ignore rules exclude the generated data directories, trained models, database files, archives, local environments and future HTML exports under `Exports/`. Existing committed exports remain tracked. Notebook outputs and HTML exports can contain complaint text, so review them before publishing. The repository's dependency manifest and lockfile belong in Git.

```powershell
git ls-files -- data models data.zip
git check-ignore -v -- data/raw/COMPLAINTS_RECEIVED_2020-2024.zip models/retrieval/retrieval_full_matrix.npz
```

The first command should print nothing. The second shows which rules cover sample artifacts. Ignore rules apply to untracked files. They do not remove files from earlier commits.

## Dataset and scope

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
| Similarity retrieval | Saved held-out TF-IDF results in `test_retrieval_summary.csv` | Shared-component relevance is a proxy for relatedness. |

## Research limitations and responsible use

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
