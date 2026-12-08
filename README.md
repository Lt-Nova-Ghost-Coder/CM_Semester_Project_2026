# Agentic Multi-Source Clinical Reasoning for Evidence-Based ED Diagnosis Assessment

This research prototype predicts one of 11 broad ED diagnosis categories from
information available by a fixed two-hour assessment cutoff. It is not a
clinically validated diagnostic tool and must not be used for clinical
decision-making. Verification checks evidence consistency and provenance; it
does not establish that a diagnosis is clinically correct.

## Status and authoritative results

The latest corrected implementation uses versioned TRAIN-only medication
discovery and deterministic diagnosis rules. The authoritative development
results are in
[`outputs/feature_leakage_correction_report.md`](outputs/feature_leakage_correction_report.md)
and the detailed reports in
[`outputs/feature_leakage_correction_v2/`](outputs/feature_leakage_correction_v2/).
Root-level and `outputs/pre_correction_v1/` reports are retained as historical
research results; do not treat their pre-correction S3/S4 metrics as current.

The held-out TEST set has **not** been evaluated. Do not run or bypass the
gated TEST evaluator. The corrected evaluation is on VAL only. The optional
dashboard feature-set charts use preserved pre-correction metrics and are
labeled accordingly; case-level dashboard inference resolves corrected model
and mapping artifacts.

One earlier aggregate-only verification query omitted the split filter while
summarizing 11 historical-diagnosis feature columns, so its counts included
TEST feature values. It exposed no patient rows or text and accessed no TEST
labels, outcomes, predictions, or performance; it did not affect feature
discovery or model decisions. The TEST safeguard remains unused. Full incident
and evaluation details are in
[`outputs/final_project_summary.md`](outputs/final_project_summary.md).

## Data access and privacy

The project used MIMIC-IV-ED v2.2 and MIMIC-IV v3.1. Full data require the
appropriate PhysioNet credentialing and data-use authorization. The project
does not include raw or processed MIMIC data, trained model bundles, per-stay
predictions, or review exports in its source submission ZIP.

Expected local raw layout:

```text
data/raw/
  demo/
    ed/
    hosp/
  ed/
  hosp/
```

Place the locally obtained `.csv.gz` inputs in their corresponding directories.
Do not email, publicly upload, or commit raw data or patient-level derived
artifacts. Aggregate reports should also be reviewed against institutional
data-use requirements before distribution.

## Setup

Validated in the project environment with Python 3.14; the audit scripts
document Python 3.10+ as the minimum. Install dependencies from the project
root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The source ZIP intentionally excludes datasets, model artifacts, generated
DEMO case files, and aggregate output files. A clean extraction therefore
requires the appropriate local data and corrected artifacts before the
dashboard or data-dependent tests can run. The final project summary and
submission checklist are separate deliverables under `outputs/`; they are not
inside the source-only ZIP.

## Architecture and feature stages

The pipeline constructs the cohort and primary diagnosis labels, then fits
multiclass Logistic Regression and LightGBM GBT models with preprocessing
learned on TRAIN:

- **S0:** triage values and missingness, age, gender, and arrival transport.
- **S1:** S0 plus in-window vital summaries (last/min/max/mean/change, counts,
  repeat-vital indicator).
- **S2:** S1 plus normalized chief-complaint text features.
- **S3:** S2 plus strictly prior admission/ED history, rule-classified prior
  diagnoses, and the frozen top-30 medication-class flags.
- **S4:** corrected S3 inputs plus 30 result-time laboratory values and
  availability indicators. S4-Availability is an ablation using lab
  availability indicators without numeric results.

The fixed typed workflow combines intake, vitals, complaint parsing, prior
history, laboratory evidence, prediction, rule-based coordination, and
verification. Claims cite evidence IDs and retain provenance and times.
LightGBM contributions and aggregate feature importance are aligned with the
saved feature manifests; they describe model contribution, not clinical
support or causality. No external generative-AI service is required.

Availability-aware routing sends stays with validated usable lab evidence to
S4, otherwise to S3. Laboratory source/processing failures are explicitly
degraded S3 fallbacks. This remains a development candidate, not a frozen
policy.

## Run the DEMO dashboard

From the project root, ensure the local corrected versioned model/data
artifacts, aggregate dashboard metrics, and `data/demo_cases/` allowlist exist.
To regenerate the DEMO case allowlist, run:

```powershell
python src/make_demo_cases.py
```

That script uses DEMO encounters and reads the FULL cohort split lookup only to
exclude DEMO stay IDs that overlap FULL TEST. Its generated
`data/demo_cases/verified_results_demo.json` is a per-stay derived artifact;
keep it local and exclude it from submissions.

Launch the dashboard:

```powershell
python -m streamlit run app/streamlit_app.py
```

Encounter exploration loads DEMO records only. The live prediction uses the
corrected versioned S3 model and corrected DEMO medication/diagnosis mappings;
the S4 laboratory model and feature manifest use the corrected FULL model
artifact set. The optional synthetic laboratory fixture is explicitly labeled,
is for the DEMO display/routing demonstration only, and is not model evaluation.
DEMO stays are illustrative and may overlap model development data.

The dashboard's historical feature-set charts are identified as
pre-correction. For current corrected metrics, use the versioned report linked
above; do not regenerate `outputs/metrics/` from the preserved root
pre-correction reports and present those values as corrected results.

## Audit, workflow, and tests

The raw-data audit defaults to DEMO:

```powershell
python src/01_audit.py
```

For a local FULL raw-data audit, whose output is aggregate-only:

```powershell
python src/01_audit.py --data-dir data/raw
```

The frozen reports already contain the corrected VAL evaluation. If an
authorized rerun is needed, direct the workflow and routing outputs to the
versioned correction directory so the root-level historical reports are not
overwritten:

```powershell
python -c "import runpy; from pathlib import Path; m=runpy.run_path('src/04_workflow_eval.py'); m['run_evaluation'](Path('outputs/feature_leakage_correction_v2'))"
python -c "import runpy; from pathlib import Path; m=runpy.run_path('src/10_s4_integration.py'); m['run'](Path('outputs/feature_leakage_correction_v2'))"
```

These are development/VAL workflows, not TEST evaluation. The 2,000-stay
workflow evaluation also counts TEST stay IDs for the DEMO-overlap exclusion;
it does not read TEST features, labels, or outcomes. It may write local DEMO
review outputs.

Run the test suite from a provisioned project checkout:

```powershell
python -m pytest
```

The latest recorded result was **89 passed**. Some application tests require
local DEMO data, corrected artifacts, and the aggregate dashboard files.

## Fixed prediction-time protocol and limitations

The system performs a **retrospective assessment at `intime + 2 hours`**. It is
not a guaranteed real-time prediction made while a patient remains in the ED.
Some eligible measurements can be charted or result-available after ED
departure but before the fixed cutoff. Admission linkage, ED departure
metadata, and timestamp availability are retrospective limitations. Lab
availability is incomplete and can reflect clinical testing patterns. Broad
diagnosis labels, class imbalance, data linkage, DEMO overlap, and lack of
independent external validation also limit interpretation.

The TEST set remains unused for prediction/evaluation, and the existing
safeguard remains unconsumed. No final inference policy has been frozen.
