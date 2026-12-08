# Running Clinical Agent

**Agentic Multi-Source Clinical Reasoning for Evidence-Based ED Diagnosis Assessment**

This guide covers local installation, dataset preparation, pipeline order and dashboard execution. The repository is source-only: datasets, processed features and trained models are not included.

## 1. Prerequisites

- Python 3.10 or later (prefer the version used by the original project environment).
- Git, pip and a terminal or VS Code.
- Sufficient RAM and disk space for MIMIC data, intermediate Parquet files and model training. The full laboratory table contains over 158 million events.
- Authorized PhysioNet access and the applicable data-use agreements for FULL datasets.

Open a terminal in the cloned or extracted `clinical-agent` directory. All commands below are relative to this directory.

## 2. Python environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and retry.

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the repository does not contain a requirements file, the known core dependencies are:

```bash
python -m pip install duckdb pandas numpy pyarrow scikit-learn lightgbm xgboost shap matplotlib plotly streamlit pytest joblib
```

Prefer the original pinned dependency versions for reproducibility and serialized model compatibility. The fallback list is not a verified lockfile.

## 3. Download datasets

Download from PhysioNet using your own authorized account. Do not share credentials or restricted files.

| Dataset | Version | Link |
|---|---|---|
| MIMIC-IV-ED | 2.2 | https://physionet.org/content/mimic-iv-ed/2.2/ |
| MIMIC-IV | 3.1 | https://physionet.org/content/mimiciv/3.1/ |
| MIMIC-IV-ED Demo | 2.2 | https://physionet.org/content/mimic-iv-ed-demo/2.2/ |
| MIMIC-IV Clinical Database Demo | 2.2 | https://physionet.org/content/mimic-iv-demo/2.2/ |

Download the following tables from the respective ED and hospital modules. Preserve the original compressed CSV filenames. Do not mix FULL and DEMO records.

## 4. Data folder structure

Create the following directories if they are absent:

```text
clinical-agent/
├── data/
│   ├── raw/
│   │   ├── ed/
│   │   │   ├── edstays.csv.gz
│   │   │   ├── triage.csv.gz
│   │   │   ├── vitalsign.csv.gz
│   │   │   ├── diagnosis.csv.gz
│   │   │   └── medrecon.csv.gz
│   │   ├── hosp/
│   │   │   ├── patients.csv.gz
│   │   │   ├── admissions.csv.gz
│   │   │   ├── diagnoses_icd.csv.gz
│   │   │   ├── d_labitems.csv.gz
│   │   │   └── labevents.csv.gz
│   │   └── demo/
│   │       ├── ed/       # corresponding DEMO ED tables
│   │       └── hosp/     # corresponding DEMO hospital tables
│   ├── demo_cases/
│   └── processed/
├── models/
├── outputs/
├── src/
├── app/
├── tests/
└── README.md
```

The DEMO layout shown is the intended module-based layout; check the repository README and loader if the downloaded DEMO archive uses a different nesting structure. Avoid extra version-number directories between the loader's expected directory and the tables. DEMO laboratory data may be absent; the application has a separate labeled synthetic laboratory fixture.

The large FULL `labevents.csv.gz` is converted locally to Parquet by the laboratory preparation pipeline. Do not load the entire table into Pandas. Keep the original compressed file.

## 5. Choose an execution path

### A. Run the existing corrected application (recommended)

If you already have the authorized local artifacts from a completed build, preserve their original paths, including:

```text
data/processed/full/corrections/feature_leakage_v2/
data/processed/demo/corrections/feature_leakage_v2/
models/full/corrections/feature_leakage_v2/
```

Keep the associated feature mappings, model bundles, calibration artifacts, configuration, manifests and required base artifacts together. Keep the DEMO data and required local runtime inputs available. Do not combine corrected mappings with pre-correction models or rename versioned directories.

Proceed to Section 7. No retraining is needed.

### B. Rebuild from source

A fresh source-only clone requires data preparation and model fitting. DEMO data alone cannot reproduce the reported FULL-trained models or validation metrics.

**Important:** The available research reports establish the pipeline stages and artifact paths, but do not establish a fully tested fresh-clone command sequence for the final correction script. Check the current README and each script's argument parser before executing the stages below. Do not assume every script accepts the same flags. Use a separate local workspace to avoid overwriting an existing completed run.

## 6. Offline pipeline order

### Step 1 — Audit datasets

Historical documented audit commands:

```bash
python src/01_audit.py --data-dir data/raw/demo
python src/01_audit.py --data-dir data/raw
```

Check `outputs/audit_report.md` for table availability, cohort statistics and laboratory linkage. Confirm the current script still accepts these paths.

### Step 2 — Construct cohort and S0–S3 features

The documented FULL feature-generation command is:

```bash
python src/02_cohort_features.py --data-dir full
```

Inspect the DEMO option before generating DEMO features:

```bash
python src/02_cohort_features.py --help
```

Generate both FULL and DEMO processed artifacts using the supported options. The final implementation requires TRAIN-only medication discovery and matching FULL/DEMO mappings. Verify the resulting mapping provenance.

### Step 3 — Train baseline models

```bash
python src/03_models.py --help
```

Use the documented TRAIN/VAL development training mode for FULL data. This stage produces the S0–S3 models and associated preprocessing/configuration artifacts. Do not use final evaluation flags.

### Step 4 — Generate S4 laboratory features

```bash
python src/08_s4_features.py --help
```

Follow the supported FULL feature-generation options. Ensure the laboratory source preparation/Parquet conversion is complete first. S4 adds 30 laboratory-related inputs to S3. Keep the generated S4 features aligned with the original cohort.

### Step 5 — Train S4 models

```bash
python src/09_s4_model.py --help
```

Use the supported development training mode to generate S4 and S4-Availability models and their manifests. No held-out TEST inference is required.

### Step 6 — Integrate the workflow and corrected artifacts

The final submitted version uses corrected feature mappings and versioned model bundles. Relevant entry points are:

| Script | Purpose |
|---|---|
| `src/10_s4_integration.py` | S3/S4 routing and integration evaluation |
| `src/11_feature_leakage_correction.py` | Targeted feature correction and affected-model retraining |
| `src/04_workflow_eval.py` | Workflow evaluation |

Inspect the current README and script entry points to determine the exact supported arguments and prerequisites. In particular, the correction script was originally executed against existing baseline artifacts; its ability to bootstrap a fresh clone has not been established. Do not blindly run it on an empty workspace. If baseline prerequisites or the final correction sequence are missing, obtain the maintainer's verified rebuild instructions before proceeding.

The corrected FULL and DEMO processed artifacts and corrected model bundles must exist at the versioned paths in Section 5 before using the final dashboard. The runtime checks mapping/model compatibility. Do not bypass these checks.

## 7. Launch the dashboard

From the project root, with the environment active:

```bash
python -m streamlit run app/streamlit_app.py
```

Open the URL printed by Streamlit (normally http://localhost:8501).

1. Select an allowed DEMO encounter.
2. Inspect triage, vitals, chief complaint and historical evidence.
3. Display the ranked diagnosis categories and selected model.
4. Inspect the evidence-linked explanations and verification caveats.
5. Select the explicitly labeled synthetic laboratory fixture to demonstrate the S4 route.

S3 is selected when usable laboratory evidence is absent; S4 is selected when it is present. Synthetic examples demonstrate functionality, not clinical performance.

## 8. Run software tests

```bash
python -m pytest
```

The completed local project recorded 89 passing tests. Some integration tests require local data and model artifacts and may not pass in a bare source-only clone.

## 9. Troubleshooting

| Problem | Suggested action |
|---|---|
| ModuleNotFoundError | Activate the virtual environment and reinstall dependencies. |
| Missing raw data | Check filenames, module directories and dataset versions. |
| Missing processed features | Complete the corresponding data preparation stages. |
| Missing model bundle | Restore authorized matching artifacts or complete the verified training pipeline. |
| Mapping/checksum mismatch | Use matching corrected data and model versions; do not disable validation. |
| Memory/disk errors | Check available storage and use the DuckDB/Parquet pipeline. |
| Dashboard not opening | Use the local URL printed in the terminal. |

## 10. Privacy and evaluation restrictions

- Never commit FULL MIMIC data, patient-level features, predictions, restricted derived artifacts or credentials to GitHub.
- Keep the dashboard encounter source DEMO-only.
- Do not run `src/03_models.py --data-dir full --final` or use `--force` to bypass the TEST safeguard. The final evaluator was not extended to the corrected adaptive policy.
- Reported performance is development/VAL-only. No final TEST evaluation was performed.
- This is a retrospective two-hour research prototype, not a clinically validated diagnostic tool.

For methodology and results, refer to `README.md`, `final_project_summary.md` and `feature_leakage_correction_report.md` if supplied separately.
