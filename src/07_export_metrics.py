"""Export aggregate metrics from existing Markdown reports without recomputing them."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _read_report(root: Path, name: str) -> list[str]:
    path = root / "outputs" / name
    if not path.is_file():
        raise FileNotFoundError(f"Required aggregate report is missing: {path}")
    return path.read_text(encoding="utf-8").splitlines()


def _table_after(lines: list[str], heading: str) -> list[dict[str, str]]:
    try:
        heading_index = lines.index(heading)
    except ValueError as exc:
        raise ValueError(f"Required report section is missing: {heading}") from exc

    table_start = next(
        (index for index in range(heading_index + 1, len(lines))
         if lines[index].strip().startswith("|")),
        None,
    )
    if table_start is None:
        raise ValueError(f"Table missing under report section: {heading}")

    raw_header = [
        cell.strip() for cell in lines[table_start].strip().strip("|").split("|")
    ]
    header: list[str] = []
    seen: dict[str, int] = {}
    for cell in raw_header:
        duplicate_number = seen.get(cell, 0)
        seen[cell] = duplicate_number + 1
        header.append(cell if duplicate_number == 0 else f"{cell}.{duplicate_number}")
    rows: list[dict[str, str]] = []
    for line in lines[table_start + 1 :]:
        stripped = line.strip()
        if not stripped.startswith("|"):
            break
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if cells and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        if len(cells) != len(header):
            raise ValueError(f"Malformed table row under report section: {heading}")
        rows.append(dict(zip(header, cells)))
    if not rows:
        raise ValueError(f"Empty table under report section: {heading}")
    return rows


def _number(value: str, field: str) -> float:
    cleaned = value.strip().replace(",", "")
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1]
    try:
        result = float(cleaned)
    except ValueError as exc:
        raise ValueError(f"Could not parse {field} as a number: {value!r}") from exc
    if not (result == result and abs(result) != float("inf")):
        raise ValueError(f"Non-finite number in {field}: {value!r}")
    return result


def _count(value: str, field: str) -> int:
    number = _number(value, field)
    if not number.is_integer():
        raise ValueError(f"Expected an integer in {field}: {value!r}")
    return int(number)


def _percent_fraction(value: str, field: str) -> float:
    return _number(value, field) / 100.0


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _expect_rows(
    rows: list[dict[str, str]],
    expected: int,
    section: str,
) -> None:
    if len(rows) != expected:
        raise ValueError(
            f"Unexpected row count in {section}: expected {expected}, found {len(rows)}"
        )


def export_metrics(root: Path = ROOT) -> list[Path]:
    outputs = root / "outputs"
    model = _read_report(root, "model_report.md")
    workflow = _read_report(root, "workflow_report.md")
    verifier = _read_report(root, "verifier_audit.md")
    shuffle = _read_report(root, "label_shuffle_report.md")
    lexicon = _read_report(root, "uncovered_tokens.md")
    metrics_dir = outputs / "metrics"
    written: list[Path] = []

    aggregate_rows = _table_after(model, "## Aggregate metrics")
    aggregate_all = [
        row for row in aggregate_rows
        if row["Population"] == "all"
    ]
    _expect_rows(aggregate_all, 8, "model aggregate metrics (all population)")
    ablation: dict[str, dict[str, dict[str, float | int]]] = {}
    for row in aggregate_all:
        feature_set, model_name = row["Feature set"], row["Model"]
        if feature_set not in {"S0", "S1", "S2", "S3"}:
            raise ValueError(f"Unexpected feature set in aggregate table: {feature_set}")
        ablation.setdefault(feature_set, {})[model_name] = {
            "stays": _count(row["Stays"], "Stays"),
            "macro_f1": _number(row["Macro-F1"], "Macro-F1"),
            "macro_f1_ci_low": _number(row["Macro-F1 CI low"], "Macro-F1 CI low"),
            "macro_f1_ci_high": _number(row["Macro-F1 CI high"], "Macro-F1 CI high"),
            "top1": _number(row["Top-1"], "Top-1"),
            "top3": _number(row["Top-3"], "Top-3"),
            "top3_ci_low": _number(row["Top-3 CI low"], "Top-3 CI low"),
            "top3_ci_high": _number(row["Top-3 CI high"], "Top-3 CI high"),
        }
    if set(ablation) != {"S0", "S1", "S2", "S3"} or any(
        set(models) != {"logistic", "gbt"} for models in ablation.values()
    ):
        raise ValueError("Ablation table is missing an S0-S3 model result.")
    path = metrics_dir / "ablation.json"
    _write_json(path, {"population": "all", "feature_sets": ablation})
    written.append(path)

    per_class_rows = _table_after(model, "## Per-class metrics")
    per_class = [
        row for row in per_class_rows
        if row["Model"] == "gbt"
        and row["Population"] == "all"
        and row["Feature set"] in {"S0", "S3"}
    ]
    _expect_rows(per_class, 22, "per-class metrics (S0/S3 GBT all population)")
    class_f1: dict[str, dict[str, float]] = {}
    for row in per_class:
        class_f1.setdefault(row["Class"], {})[row["Feature set"]] = _number(
            row["F1"], "per-class F1"
        )
    if any(set(values) != {"S0", "S3"} for values in class_f1.values()):
        raise ValueError("Per-class F1 table does not contain paired S0/S3 rows.")
    path = metrics_dir / "per_class_f1.json"
    _write_json(path, {"model": "gbt", "population": "all", "classes": class_f1})
    written.append(path)

    confusion_rows = _table_after(model, "## Row-normalized confusion matrices")
    confusion_rows = [
        row for row in confusion_rows
        if row["Feature set"] == "S3"
        and row["Model"] == "gbt"
        and row["Population"] == "all"
    ]
    if len(confusion_rows) != 11:
        raise ValueError(
            "S3 GBT row-normalized confusion matrix must have exactly 11 actual classes."
        )
    predicted_classes = [
        key for key in confusion_rows[0]
        if key not in {"Feature set", "Model", "Population", "Actual class"}
    ]
    if len(predicted_classes) != 11:
        raise ValueError("Confusion matrix must contain 11 predicted classes.")
    if {row["Actual class"] for row in confusion_rows} != set(predicted_classes):
        raise ValueError("Confusion matrix actual and predicted class labels differ.")
    confusion = {
        row["Actual class"]: {
            label: _number(row[label], f"confusion[{row['Actual class']}][{label}]")
            for label in predicted_classes
        }
        for row in confusion_rows
    }
    path = metrics_dir / "confusion_matrix_s3_gbt.json"
    _write_json(path, {"classes": predicted_classes, "rows": confusion})
    written.append(path)

    population_rows = [
        row for row in aggregate_rows
        if row["Model"] == "gbt" and row["Feature set"] in {"S0", "S1", "S2", "S3"}
    ]
    _expect_rows(population_rows, 8, "all vs non-symptom GBT metrics")
    populations: dict[str, dict[str, dict[str, float | int]]] = {}
    for row in population_rows:
        populations.setdefault(row["Feature set"], {})[row["Population"]] = {
            "stays": _count(row["Stays"], "Stays"),
            "macro_f1": _number(row["Macro-F1"], "Macro-F1"),
            "top1": _number(row["Top-1"], "Top-1"),
            "top3": _number(row["Top-3"], "Top-3"),
        }
    if any(set(value) != {"all", "non-symptom"} for value in populations.values()):
        raise ValueError("GBT population metrics need all and non-symptom rows.")
    path = metrics_dir / "populations.json"
    _write_json(path, {"feature_sets": populations})
    written.append(path)

    selective_rows = _table_after(workflow, "## FULL VAL selective prediction")
    _expect_rows(selective_rows, 17, "FULL VAL selective prediction")
    selective = [
        {
            "threshold": _number(row["Top-1 score threshold"], "score threshold"),
            "stays_kept": _count(row["Stays kept"], "stays kept"),
            "coverage": _percent_fraction(row["Coverage"], "coverage"),
            "top1_accuracy": _percent_fraction(row["Top-1 accuracy"], "top-1 accuracy"),
            "top3_accuracy": _percent_fraction(row["Top-3 accuracy"], "top-3 accuracy"),
        }
        for row in selective_rows
    ]
    path = metrics_dir / "abstention.json"
    _write_json(path, {"dataset": "FULL VAL", "points": selective})
    written.append(path)

    status_rows = _table_after(workflow, "## FULL VAL accuracy by verification status")
    caveat_rows = _table_after(verifier, "## C. Verification-status and caveat-group accuracy")
    status = [
        {
            "status": row["Verification status"],
            "stays": _count(row["Stays"], "status stays"),
            "top1_accuracy": _percent_fraction(row["Top-1 accuracy"], "status top-1"),
            "top3_accuracy": _percent_fraction(row["Top-3 accuracy"], "status top-3"),
            "macro_f1": _percent_fraction(row["Macro-F1"], "status macro-F1"),
        }
        for row in status_rows
    ]
    caveats = [
        {
            "group": row["Group"],
            "stays": _count(row["Stays"], "caveat stays"),
            "top1_accuracy": _percent_fraction(row["Top-1 accuracy"], "caveat top-1"),
            "top3_accuracy": _percent_fraction(row["Top-3 accuracy"], "caveat top-3"),
        }
        for row in caveat_rows
        if row["Dataset"] == "FULL VAL"
    ]
    if not status or not caveats:
        raise ValueError("Status/caveat accuracy tables contain no FULL VAL rows.")
    path = metrics_dir / "accuracy_by_status.json"
    _write_json(path, {"full_status": status, "full_caveat_groups": caveats})
    written.append(path)

    kind_rows = _table_after(verifier, "## B. Event counts by kind")
    if len(kind_rows) != 8:
        raise ValueError("Verifier event counts must contain four kinds per dataset.")
    kinds = [
        {
            "dataset": row["Dataset"],
            "kind": row["Kind"],
            "count": _count(row["Count"], "verifier event count"),
            "share": _percent_fraction(row["% of events"], "verifier event share"),
        }
        for row in kind_rows
    ]
    path = metrics_dir / "verifier_counts_by_kind.json"
    _write_json(path, kinds)
    written.append(path)

    stress_rows = _table_after(
        workflow, "## Synthetic error-injection stress test (not a result about real data)"
    )
    stress = [
        {
            "fault": row["Injected fault"],
            "attempts": _count(row["Attempts"], "stress attempts"),
            "caught_with_verifier": _count(row["Caught with verifier"], "caught with verifier"),
            "catch_rate_with_verifier": _percent_fraction(
                row["Catch rate"], "catch rate with verifier"
            ),
            "caught_without_verifier": _count(
                row["Caught without verifier"], "caught without verifier"
            ),
            "catch_rate_without_verifier": _percent_fraction(
                row["Catch rate.1"], "catch rate without verifier"
            ),
        }
        for row in stress_rows
    ]
    if not stress:
        raise ValueError("Synthetic stress-test table is empty.")
    path = metrics_dir / "synthetic_stress_test.json"
    _write_json(path, stress)
    written.append(path)

    shuffle_rows = _table_after(shuffle, "# Label-shuffle sanity check")
    _expect_rows(shuffle_rows, 4, "label-shuffle results")
    shuffle_metrics = [
        {
            "feature_set": row["Feature set"],
            "model": row["Model"],
            "macro_f1": _number(row["Validation macro-F1"], "shuffled macro-F1"),
            "top1_accuracy": _number(row["Validation top-1 accuracy"], "shuffled top-1"),
            "top3_accuracy": _number(row["Validation top-3 accuracy"], "shuffled top-3"),
        }
        for row in shuffle_rows
    ]
    path = metrics_dir / "label_shuffle.json"
    _write_json(path, shuffle_metrics)
    written.append(path)

    overview_rows = _table_after(lexicon, "## Coverage and polarity")
    category_rows = _table_after(
        lexicon,
        "Category coverage is the share of complaints with the corresponding primary "
        "diagnosis category that matched at least one lexicon concept, regardless of polarity.",
    )
    coverage = [
        {
            "dataset": row["Dataset"],
            "complaints": _count(row["Complaints"], "lexicon complaint count"),
            "before": _percent_fraction(row["V2 coverage before"], "V2 coverage"),
            "after": _percent_fraction(row["V3 coverage after"], "V3 coverage"),
            "negated_or_uncertain_count": _count(
                row["Complaints with >=1 negated/uncertain concept"],
                "negated or uncertain count",
            ),
            "negated_or_uncertain_share": _percent_fraction(
                row["Share of complaints"], "negated or uncertain share"
            ),
        }
        for row in overview_rows
    ]
    category_coverage = [
        {
            "dataset": row["Dataset"],
            "category": row["Primary diagnosis category"],
            "complaints": _count(row["Complaints"], "category complaint count"),
            "before": _percent_fraction(row["V2 coverage before"], "category V2 coverage"),
            "after": _percent_fraction(row["V3 coverage after"], "category V3 coverage"),
        }
        for row in category_rows
    ]
    if not coverage or not category_coverage:
        raise ValueError("Lexicon coverage tables are empty.")
    path = metrics_dir / "lexicon_coverage.json"
    _write_json(path, {"overall": coverage, "by_category": category_coverage})
    written.append(path)

    return written


if __name__ == "__main__":
    files = export_metrics()
    print(f"Exported {len(files)} aggregate metric files to outputs/metrics/.")
