"""Aggregate blinded-review scoring with stay-clustered uncertainty intervals."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
BOOTSTRAP_RESAMPLES = 2000


def _parse_supported(value: Any) -> bool | None:
    if pd.isna(value) or str(value).strip() == "":
        return None
    normalized = str(value).strip().lower()
    if normalized in {"yes", "y", "true", "1", "supported"}:
        return True
    if normalized in {"no", "n", "false", "0", "unsupported"}:
        return False
    raise ValueError(f"Unrecognized reviewer support value: {normalized!r}")


def clustered_bootstrap_rate(
    frame: pd.DataFrame,
    *,
    stay_column: str = "stay_id",
    outcome_column: str = "unsupported",
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
) -> tuple[float, float, float]:
    if frame.empty:
        raise ValueError("At least one completed review is required.")
    if resamples < 1:
        raise ValueError("resamples must be positive.")
    grouped = {
        stay: group[outcome_column].astype(float).to_numpy()
        for stay, group in frame.groupby(stay_column, sort=False)
    }
    stays = list(grouped)
    observed_values = np.concatenate(list(grouped.values()))
    observed = float(np.mean(observed_values))
    rng = np.random.default_rng(seed)
    estimates = np.empty(resamples, dtype=float)
    for index in range(resamples):
        selected = rng.choice(len(stays), size=len(stays), replace=True)
        sampled_values = [
            grouped[stays[int(position)]]
            for position in selected
        ]
        estimates[index] = float(np.mean(np.concatenate(sampled_values)))
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return observed, float(lower), float(upper)


def score_review(
    sheet_path: Path,
    key_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    sheet = pd.read_csv(sheet_path, dtype={"stay_id": str})
    key = pd.read_csv(key_path, dtype=str)
    required = {"stay_id", "system_blinded", "reviewer_supported"}
    if required - set(sheet.columns):
        raise ValueError("Review sheet is missing required columns.")
    if {"system_blinded", "system"} - set(key.columns):
        raise ValueError("Review key is missing required columns.")
    mapping = dict(zip(key["system_blinded"], key["system"]))
    if set(sheet["system_blinded"].dropna()) - set(mapping):
        raise ValueError("Review sheet contains blinded codes missing from the key.")

    reviewer_columns = [
        column
        for column in sheet.columns
        if column.startswith("reviewer") and column.endswith("supported")
    ]
    if not reviewer_columns:
        raise ValueError("No reviewer-supported columns found.")
    normalized = sheet.copy()
    for column in reviewer_columns:
        normalized[column] = normalized[column].map(_parse_supported)
    first_reviewer = reviewer_columns[0]
    normalized = normalized[normalized[first_reviewer].notna()].copy()
    if normalized.empty:
        raise ValueError("No completed reviewer_supported values were found.")
    normalized["unsupported"] = ~normalized[first_reviewer].astype(bool)
    normalized["system"] = normalized["system_blinded"].map(mapping)

    report_rows = []
    estimates: dict[str, tuple[float, float, float]] = {}
    for system in sorted(normalized["system"].unique()):
        subset = normalized[normalized["system"] == system]
        estimate = clustered_bootstrap_rate(subset)
        estimates[system] = estimate
        report_rows.append(
            {
                "system": system,
                "claims_reviewed": len(subset),
                "stays_reviewed": subset["stay_id"].nunique(),
                "unsupported_rate": estimate[0],
                "ci_low": estimate[1],
                "ci_high": estimate[2],
            }
        )

    kappa = None
    if len(reviewer_columns) >= 2:
        first, second = reviewer_columns[:2]
        paired = normalized[
            normalized[first].notna() & normalized[second].notna()
        ]
        if len(paired) >= 2:
            kappa = float(
                cohen_kappa_score(
                    paired[first].astype(bool),
                    paired[second].astype(bool),
                )
            )

    lines = [
        "# Blinded review scoring",
        "",
        "Aggregate review outcomes only. Confidence intervals resample stays as clusters (2,000 replicates, seed 42).",
        "",
        "| System | Claims reviewed | Stays reviewed | Unsupported rate | Clustered bootstrap 95% CI |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report_rows:
        lines.append(
            f"| {row['system']} | {row['claims_reviewed']} | {row['stays_reviewed']} | "
            f"{row['unsupported_rate']:.2%} | "
            f"[{row['ci_low']:.2%}, {row['ci_high']:.2%}] |"
        )
    if kappa is None:
        lines.extend(
            [
                "",
                "Cohen's kappa was not calculated: fewer than two reviewer-supported columns have at least two paired completed ratings.",
            ]
        )
    else:
        lines.extend(["", f"Cohen's kappa between the first two completed reviewer columns: {kappa:.4f}."])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "systems": report_rows,
        "cohen_kappa": kappa,
        "reviewed_claims": len(normalized),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sheet",
        type=Path,
        default=ROOT / "outputs" / "review_sample_demo.csv",
    )
    parser.add_argument(
        "--key",
        type=Path,
        default=ROOT / "outputs" / "review_key.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "review_score_report.md",
    )
    arguments = parser.parse_args()
    result = score_review(arguments.sheet, arguments.key, arguments.output)
    print(f"Review scoring complete: {result['reviewed_claims']} completed claims.")


if __name__ == "__main__":
    main()
