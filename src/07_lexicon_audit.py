"""Aggregate frequency and coverage diagnostics for complaint lexicon V3."""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import duckdb


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents.prediction import EXPECTED_CLASSES  # noqa: E402
from agents.text import normalize_abbreviations, parse_text, parse_text_v2  # noqa: E402


TOKEN_PATTERN = re.compile(r"[a-z]+")
MIN_TOKEN_COUNT = 500
MAX_TOKENS = 150


def _parquet(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def stream_complaints(
    data_dir: str,
) -> Any:
    processed = ROOT / "data" / "processed" / data_dir
    cohort = _parquet(processed / "cohort.parquet")
    triage = _parquet(processed / "triage.parquet")
    labels = _parquet(processed / "labels.parquet")
    connection = duckdb.connect(database=":memory:")
    try:
        split_filter = (
            "WHERE c.split IN ('train', 'val')" if data_dir == "full" else ""
        )
        cursor = connection.execute(
            f"""
            SELECT t.chiefcomplaint, l.category
            FROM read_parquet({cohort}) c
            JOIN read_parquet({triage}) t USING (stay_id)
            JOIN read_parquet({labels}) l USING (stay_id)
            {split_filter}
            ORDER BY c.stay_id
            """
        )
        while batch := cursor.fetchmany(5000):
            yield from batch
    finally:
        connection.close()


def _tokens(text: str) -> list[str]:
    cleaned = normalize_abbreviations(text)
    return TOKEN_PATTERN.findall(cleaned)


def collect_metrics(data_dir: str) -> dict[str, Any]:
    complaint_count = 0
    before_concept_count = 0
    after_concept_count = 0
    uncertain_count = 0
    category_counts = {
        category: {"complaints": 0, "before": 0, "after": 0}
        for category in EXPECTED_CLASSES
    }
    uncovered_tokens: Counter[str] = Counter()
    for complaint, category_value in stream_complaints(data_dir):
        if not isinstance(complaint, str) or not complaint.strip():
            continue
        category = str(category_value)
        complaint_count += 1
        category_counts.setdefault(
            category, {"complaints": 0, "before": 0, "after": 0}
        )
        category_counts[category]["complaints"] += 1
        before_matches = parse_text_v2(complaint)
        current_matches = parse_text(complaint)
        before_found = bool(before_matches)
        after_found = bool(current_matches)
        before_concept_count += int(before_found)
        after_concept_count += int(after_found)
        category_counts[category]["before"] += int(before_found)
        category_counts[category]["after"] += int(after_found)
        uncertain_count += int(
            any(
                polarity in {"NEGATED", "UNCERTAIN"}
                for _, _, _, polarity in current_matches
            )
        )
        if data_dir == "full" and not after_found:
            tokens = _tokens(complaint)
            uncovered_tokens.update(tokens)
            uncovered_tokens.update(
                f"{first} {second}"
                for first, second in zip(tokens, tokens[1:])
            )
    top_tokens = [
        (token, count)
        for token, count in sorted(
            uncovered_tokens.items(),
            key=lambda item: (-item[1], item[0]),
        )
        if count >= MIN_TOKEN_COUNT
    ][:MAX_TOKENS]
    return {
        "complaints": complaint_count,
        "before_count": before_concept_count,
        "after_count": after_concept_count,
        "before_rate": before_concept_count / complaint_count if complaint_count else 0.0,
        "after_rate": after_concept_count / complaint_count if complaint_count else 0.0,
        "uncertain_count": uncertain_count,
        "uncertain_rate": uncertain_count / complaint_count if complaint_count else 0.0,
        "categories": category_counts,
        "top_tokens": top_tokens,
    }


def _percent(value: float) -> str:
    return f"{100 * value:.2f}%"


def write_report(full: dict[str, Any], demo: dict[str, Any]) -> Path:
    lines = [
        "# Chief-complaint lexicon V3 diagnostics",
        "",
        "Aggregate-only report. Full complaint strings are processed locally and never written; token rows are individual unigram/bigram aggregates requested for lexicon review.",
        "",
        "## Coverage and polarity",
        "",
        "| Dataset | Complaints | V2 coverage before | V3 coverage after | Complaints with >=1 negated/uncertain concept | Share of complaints |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| FULL train+val | {full['complaints']} | {_percent(full['before_rate'])} | {_percent(full['after_rate'])} | {full['uncertain_count']} | {_percent(full['uncertain_rate'])} |",
        f"| DEMO | {demo['complaints']} | {_percent(demo['before_rate'])} | {_percent(demo['after_rate'])} | {demo['uncertain_count']} | {_percent(demo['uncertain_rate'])} |",
        "",
        "Category coverage is the share of complaints with the corresponding primary diagnosis category that matched at least one lexicon concept, regardless of polarity.",
        "",
        "| Dataset | Primary diagnosis category | Complaints | V2 coverage before | V3 coverage after |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for dataset_name, metrics in (("FULL train+val", full), ("DEMO", demo)):
        for category in EXPECTED_CLASSES:
            values = metrics["categories"][category]
            count = values["complaints"]
            lines.append(
                f"| {dataset_name} | {category} | {count} | "
                f"{_percent(values['before'] / count if count else 0.0)} | "
                f"{_percent(values['after'] / count if count else 0.0)} |"
            )
    lines.extend(
        [
            "",
            "## Frequent tokens in FULL train+val complaints not matched by V3",
            "",
            "Unigrams and adjacent word bigrams were counted after lowercase whitespace cleaning and abbreviation normalization. Inclusion requires at least 500 occurrences; rows are sorted by count descending then token ascending, with at most 150 rows.",
            "",
            "| Token (unigram or bigram) | Count |",
            "| --- | ---: |",
        ]
    )
    lines.extend(f"| {token} | {count} |" for token, count in full["top_tokens"])
    output = ROOT / "outputs" / "uncovered_tokens.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def main() -> None:
    full = collect_metrics("full")
    demo = collect_metrics("demo")
    output = write_report(full, demo)
    print(
        "Lexicon V3 report written: "
        f"FULL train+val complaints={full['complaints']}, "
        f"V3 coverage={_percent(full['after_rate'])}; "
        f"uncovered token rows={len(full['top_tokens'])}."
    )


if __name__ == "__main__":
    main()
