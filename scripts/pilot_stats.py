"""Generate aggregate-only pilot statistics for local MIMIC-IV-Note files."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_loader import DEFAULT_CHUNK_SIZE, iter_note_chunks
from src.note_preprocessing import filter_and_separate_notes

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "pilot_stats.json"
INPUT_FILES = {
    "discharge": RAW_DIR / "discharge.csv.gz",
    "radiology": RAW_DIR / "radiology.csv.gz",
}


def _label(value: Any) -> str:
    return "(null)" if pd.isna(value) else str(value)


def _distribution(values: list[int]) -> dict[str, int | float | None]:
    if not values:
        return {"min": None, "median": None, "max": None}
    series = pd.Series(values, dtype="int64")
    return {
        "min": int(series.min()),
        "median": float(series.median()),
        "max": int(series.max()),
    }


def build_pilot_stats(
    input_files: dict[str, Path] = INPUT_FILES,
    chunksize: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:
    """Aggregate statistics while retaining no note text beyond each chunk."""
    stats: dict[str, Any] = {
        "columns_loaded": [
            "note_id",
            "subject_id",
            "hadm_id",
            "note_type",
            "note_seq",
            "charttime",
            "storetime",
            "text",
        ],
        "files": {},
        "admissions_with_discharge_and_radiology": 0,
        "radiology_reports_per_qualifying_admission": {
            "min": None,
            "median": None,
            "max": None,
        },
        "radiology_rows_missing_hadm_id_share": None,
        "text_length_characters_by_note_type": {},
    }
    discharge_admissions: set[tuple[Any, Any]] = set()
    radiology_counts: Counter[tuple[Any, Any]] = Counter()
    text_lengths: defaultdict[str, list[int]] = defaultdict(list)

    for file_kind, path in input_files.items():
        file_stats: dict[str, Any] = {
            "row_count": 0,
            "note_type_value_counts": {},
            "null_counts_by_column": {},
            "rows_dropped_by_filter": {},
        }
        type_counts: Counter[str] = Counter()
        null_counts: Counter[str] = Counter()
        dropped_counts: Counter[str] = Counter()
        missing_hadm_count = 0

        for chunk in iter_note_chunks(path, chunksize=chunksize):
            file_stats["row_count"] += len(chunk)
            type_counts.update(_label(value) for value in chunk["note_type"])
            null_counts.update(
                {
                    column: int(count)
                    for column, count in chunk.isna().sum().items()
                }
            )
            if file_kind == "radiology":
                missing_hadm_count += int(chunk["hadm_id"].isna().sum())

            main_notes, addenda, chunk_drops = filter_and_separate_notes(chunk)
            dropped_counts.update(chunk_drops)
            valid_notes = pd.concat([main_notes, addenda], ignore_index=True)

            for note_type, group in valid_notes.groupby("note_type", dropna=False):
                text_lengths[_label(note_type)].extend(
                    group["text"].str.len().astype(int).tolist()
                )

            if file_kind == "discharge":
                discharge_admissions.update(
                    zip(valid_notes["subject_id"], valid_notes["hadm_id"])
                )
            elif file_kind == "radiology":
                counts = valid_notes.groupby(
                    ["subject_id", "hadm_id"], dropna=False
                ).size()
                for admission, count in counts.items():
                    radiology_counts[admission] += int(count)

        file_stats["note_type_value_counts"] = dict(sorted(type_counts.items()))
        file_stats["null_counts_by_column"] = {
            column: int(null_counts[column])
            for column in (
                "note_id",
                "subject_id",
                "hadm_id",
                "note_type",
                "note_seq",
                "charttime",
                "storetime",
                "text",
            )
        }
        file_stats["rows_dropped_by_filter"] = {
            field: int(dropped_counts[field])
            for field in ("subject_id", "hadm_id", "note_id", "charttime", "text")
        }
        stats["files"][file_kind] = file_stats
        if file_kind == "radiology":
            file_stats["missing_hadm_id_share"] = (
                missing_hadm_count / file_stats["row_count"]
                if file_stats["row_count"]
                else None
            )

    qualifying_admissions = discharge_admissions.intersection(radiology_counts)
    qualifying_radiology_counts = [
        radiology_counts[admission] for admission in qualifying_admissions
    ]
    stats["admissions_with_discharge_and_radiology"] = len(qualifying_admissions)
    stats["radiology_reports_per_qualifying_admission"] = _distribution(
        qualifying_radiology_counts
    )
    stats["radiology_rows_missing_hadm_id_share"] = stats["files"][
        "radiology"
    ].get("missing_hadm_id_share")
    stats["text_length_characters_by_note_type"] = {
        note_type: _distribution(lengths)
        for note_type, lengths in sorted(text_lengths.items())
    }
    return stats


def main() -> None:
    stats = build_pilot_stats()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        json.dump(stats, output_file, indent=2, allow_nan=False)
        output_file.write("\n")


if __name__ == "__main__":
    main()
