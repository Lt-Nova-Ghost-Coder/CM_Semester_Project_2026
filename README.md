# clinical-note-contradiction

A local-only pilot for summarizing MIMIC-IV-Note discharge and radiology notes.
The loader reads only the configured note columns. The pilot writes aggregate
statistics to `outputs/pilot_stats.json`; it does not print or log note text.
The MedNLI baseline reads local JSONL files and prints only row counts and
evaluation metrics.

## Input data

Place the MIMIC-IV-Note files at:

- `data/raw/discharge.csv.gz`
- `data/raw/radiology.csv.gz`

The files must contain `note_id`, `subject_id`, `hadm_id`, `note_type`,
`note_seq`, `charttime`, `storetime`, and `text`. Keep the dataset local and
follow the applicable MIMIC access and data-use requirements.

## Setup and run

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m scripts.pilot_stats
```

The script processes the input files in chunks and writes
`outputs/pilot_stats.json`. Row-drop counts are sequential: each filter is
applied to the rows remaining after the preceding filter. Note-type and null
counts are based on loaded rows; text lengths and admission statistics use
rows that pass all required-field filters. Missing `hadm_id` share is
calculated over all loaded radiology rows.

## Tests

Run the synthetic-data tests without loading the real dataset:

```powershell
python -m pytest
```

## MedNLI baseline

Place `mli_train_v1.jsonl`, `mli_dev_v1.jsonl`, and `mli_test_v1.jsonl` in
`data/raw/mednli/`. Then run:

```powershell
python -m pip install -r requirements.txt
python -m scripts.run_baseline
python -m pytest
```

The runner tunes `C` using only the dev split. Test metrics are produced only
when every test gold label is valid; otherwise test evaluation is skipped.
Metrics, the label map, the trained model, and confusion-matrix PNGs are saved
under `outputs/` and `models/`.

## Clinical encoder fine-tuning

The clinical encoder runner fine-tunes `emilyalsentzer/Bio_ClinicalBERT` for
three-class MedNLI. It evaluates on dev after each epoch, selects and saves
the best checkpoint by dev macro-F1, and does not evaluate on test unless
`--eval_test` is specified.

Quick CPU smoke test:

```powershell
python -m scripts.train_nli --max_train_samples 200 --batch_size 16
```

Full training run:

```powershell
python -m scripts.train_nli --batch_size 16
```

To run the one-time final test evaluation after training, add `--eval_test`.
To use a smaller locally available checkpoint, pass `--model_name
<model-or-local-path>`. If an NVIDIA GPU is present but CUDA is unavailable in
PyTorch, install the CUDA-enabled PyTorch build matching the installed CUDA
version before training; the current CPU-only PyTorch build will not use it.

The model, tokenizer, config, and label map are saved under
`models/clinical_nli/`. Aggregate metrics, per-epoch loss/macro-F1 history,
and confusion-matrix PNGs are written under `outputs/`. Training output
contains only counts and metrics, never sentences.
