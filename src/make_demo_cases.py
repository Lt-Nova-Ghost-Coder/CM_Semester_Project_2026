"""Select eight open DEMO encounters for local workflow examples."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import duckdb
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents.workflow import run_batch_with_contexts  # noqa: E402


SEED = 42


def _demo_stay_labels() -> dict[int, str]:
    processed = ROOT / "data" / "processed" / "demo"
    cohort_path = str(processed / "cohort.parquet").replace("'", "''")
    labels_path = str(processed / "labels.parquet").replace("'", "''")
    connection = duckdb.connect(database=":memory:")
    try:
        rows = connection.execute(
            f"""
            SELECT c.stay_id, l.category
            FROM read_parquet('{cohort_path}') c
            JOIN read_parquet('{labels_path}') l USING (stay_id)
            ORDER BY c.stay_id
            """
        ).fetchall()
    finally:
        connection.close()
    return {int(stay_id): str(category) for stay_id, category in rows}


def _full_split_by_stay() -> dict[int, str]:
    cohort_path = ROOT / "data" / "processed" / "full" / "cohort.parquet"
    if not cohort_path.is_file():
        raise FileNotFoundError(
            "FULL cohort split lookup is required to exclude FULL TEST overlaps."
        )
    path = str(cohort_path).replace("'", "''")
    connection = duckdb.connect(database=":memory:")
    try:
        rows = connection.execute(
            f"SELECT stay_id, split FROM read_parquet('{path}')"
        ).fetchall()
    finally:
        connection.close()
    return {int(stay_id): str(split).lower() for stay_id, split in rows}


def _demo_stay_ids() -> list[int]:
    cohort_path = ROOT / "data" / "processed" / "demo" / "cohort.parquet"
    path = str(cohort_path).replace("'", "''")
    connection = duckdb.connect(database=":memory:")
    try:
        rows = connection.execute(
            f"SELECT DISTINCT stay_id FROM read_parquet('{path}') ORDER BY stay_id"
        ).fetchall()
    finally:
        connection.close()
    return [int(row[0]) for row in rows]


def _exclude_full_test_stays(
    demo_stay_ids: list[int],
    full_splits: dict[int, str],
) -> list[int]:
    return [
        stay_id for stay_id in demo_stay_ids
        if full_splits.get(int(stay_id)) != "test"
    ]


def _select_cases(
    results: list[Any],
    labels: dict[int, str],
    full_splits: dict[int, str],
    seed: int = SEED,
) -> list[Any]:
    safe_results = [
        result
        for result in results
        if full_splits.get(int(result.encounter_id)) != "test"
        and int(result.encounter_id) in labels
    ]
    if len(safe_results) < 8:
        raise ValueError("Fewer than eight DEMO stays have two in-window vitals rows.")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(safe_results)).tolist()
    eligible = [safe_results[index] for index in order]
    split_priority = {"val": 0, "train": 1}
    eligible.sort(
        key=lambda result: split_priority.get(
            full_splits.get(int(result.encounter_id), ""), 2
        )
    )
    downgraded = [
        result for result in eligible
        if result.downgraded_claims
    ]
    selected: list[Any] = []
    selected_categories: set[str] = set()
    for result in downgraded:
        category = labels[int(result.encounter_id)]
        if category not in selected_categories:
            selected.append(result)
            selected_categories.add(category)
            break
    for result in eligible:
        if len(selected) == 8:
            break
        category = labels[int(result.encounter_id)]
        if category not in selected_categories:
            selected.append(result)
            selected_categories.add(category)
    if len(selected) < 8:
        # If the labelled categories are fewer than eight, use distinct top-ranked
        # model categories while preserving the required verifier-downgraded case.
        used = {
            result.candidate_conditions[0].label
            for result in selected
            if result.candidate_conditions
        }
        for result in eligible:
            if len(selected) == 8:
                break
            if result in selected or not result.candidate_conditions:
                continue
            category = result.candidate_conditions[0].label
            if category not in used:
                selected.append(result)
                used.add(category)
    if len(selected) != 8:
        raise ValueError("Could not select eight DEMO cases covering distinct categories.")
    if not any(result.downgraded_claims for result in selected):
        raise ValueError("No selected DEMO case was downgraded by the verifier.")
    return selected


def make_demo_cases() -> None:
    labels = _demo_stay_labels()
    full_splits = _full_split_by_stay()
    safe_demo_stay_ids = _exclude_full_test_stays(_demo_stay_ids(), full_splits)
    processed = ROOT / "data" / "processed" / "demo"
    connection = duckdb.connect(database=":memory:")
    try:
        path = str(processed / "features.parquet").replace("'", "''")
        stay_ids = [
            int(row[0])
            for row in connection.execute(
                f"""
                SELECT stay_id
                FROM read_parquet('{path}')
                WHERE coalesce(n_vitals_rows, 0) >= 2
                ORDER BY stay_id
                """
            ).fetchall()
        ]
    finally:
        connection.close()
    stay_ids = [
        stay_id for stay_id in stay_ids
        if stay_id in labels and full_splits.get(stay_id) != "test"
    ]
    contexts, results = run_batch_with_contexts(stay_ids, "demo", verify=True)
    eligible_results = [
        result
        for context, result in zip(contexts, results)
        if len(context.vitals_rows) >= 2
    ]
    selected = _select_cases(eligible_results, labels, full_splits)
    cases_dir = ROOT / "data" / "demo_cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    (cases_dir / "curated_cases.json").write_text(
        json.dumps(
            {
                "stay_ids": [int(result.encounter_id) for result in selected],
                "selection_seed": SEED,
            },
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (cases_dir / "eligible_demo_stay_ids.json").write_text(
        json.dumps(safe_demo_stay_ids, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    output_path = ROOT / "data" / "demo_cases" / "verified_results_demo.json"
    payload = [result.to_dict() for result in selected]
    output_path.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(
        f"Selected {len(selected)} DEMO encounters; "
        f"verifier downgrades present={any(result.downgraded_claims for result in selected)}."
    )


if __name__ == "__main__":
    make_demo_cases()
