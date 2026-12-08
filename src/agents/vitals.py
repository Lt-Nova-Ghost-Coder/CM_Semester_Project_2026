"""Screening cut-offs are screening cut-offs, not diagnoses."""

from __future__ import annotations

import math
from collections import defaultdict

from .evidence import make_evidence
from .intake import EncounterContext
from .schemas import NodeOutput


FIELD_RULES = {
    "temperature": ("temp_f", "°F", 80.0, 110.0),
    "heartrate": ("hr", "bpm", 20.0, 250.0),
    "resprate": ("rr", "breaths/min", 4.0, 70.0),
    "o2sat": ("spo2", "%", 50.0, 100.0),
    "sbp": ("sbp", "mmHg", 40.0, 300.0),
    "dbp": ("dbp", "mmHg", 20.0, 200.0),
}


def _numeric(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def clean_value(field: str, value: object) -> float | None:
    number = _numeric(value)
    if number is None:
        return None
    if field == "temperature" and number < 45:
        number = number * 9.0 / 5.0 + 32.0
    _, _, low, high = FIELD_RULES[field]
    if number < low or number > high:
        return None
    return number


def _screening_flag(field: str, value: float) -> str:
    if field == "heartrate":
        return "HIGH" if value > 100 else "LOW" if value < 50 else "NORMAL"
    if field == "resprate":
        return "HIGH" if value > 20 else "NORMAL"
    if field == "temperature":
        return "HIGH" if value > 100.4 else "LOW" if value < 96.8 else "NORMAL"
    if field == "o2sat":
        return "LOW" if value < 92 else "NORMAL"
    if field == "sbp":
        return "LOW" if value < 90 else "HIGH" if value > 180 else "NORMAL"
    return "NORMAL"


def _row_findings(
    context: EncounterContext,
    rows: list[dict[str, object]],
) -> list:
    findings = []
    for row in rows:
        for field, (item, unit, _, _) in FIELD_RULES.items():
            raw = row["values"].get(field)
            cleaned = clean_value(field, raw)
            if cleaned is None:
                findings.append(
                    make_evidence(
                        row["source_table"],
                        row["source_id"],
                        row["time"],
                        item,
                        None,
                        unit,
                        "INVALID",
                    )
                )
                continue
            findings.append(
                make_evidence(
                    row["source_table"],
                    row["source_id"],
                    row["time"],
                    item,
                    cleaned,
                    unit,
                    _screening_flag(field, cleaned),
                )
            )
        heart_rate = clean_value("heartrate", row["values"].get("heartrate"))
        systolic = clean_value("sbp", row["values"].get("sbp"))
        if heart_rate is not None and systolic is not None and systolic > 0:
            shock_index = heart_rate / systolic
            findings.append(
                make_evidence(
                    row["source_table"],
                    row["source_id"],
                    row["time"],
                    "shock_index",
                    shock_index,
                    "ratio",
                    "HIGH" if shock_index > 0.9 else "NORMAL",
                )
            )
    return findings


def _trend_findings(context: EncounterContext) -> list:
    by_field: dict[str, list[tuple[dict[str, object], float]]] = defaultdict(list)
    for row in context.vitals_rows:
        for field in FIELD_RULES:
            value = clean_value(field, row["values"].get(field))
            if value is not None:
                by_field[field].append((row, value))
    findings = []
    for field, observations in by_field.items():
        if len(observations) < 2:
            continue
        first_row, first_value = observations[0]
        last_row, last_value = observations[-1]
        difference = last_value - first_value
        flag = "UP" if difference > 0 else "DOWN" if difference < 0 else "STABLE"
        item = f"{field}_trend"
        source_id = f"trend|{first_row['source_id']}|{last_row['source_id']}"
        findings.append(
            make_evidence(
                "vitalsign",
                source_id,
                last_row["time"],
                item,
                difference,
                FIELD_RULES[field][1],
                flag,
            )
        )
    return findings


def run(context: EncounterContext) -> NodeOutput:
    triage_findings = _row_findings(context, context.triage_rows)
    vitals_findings = _row_findings(context, context.vitals_rows)
    trend_findings = _trend_findings(context)
    findings = triage_findings + vitals_findings + trend_findings
    notes = []
    if not context.triage_rows:
        notes.append("triage missing")
    if not context.vitals_rows:
        notes.append("no vitals in window")
    if context.vitals_rows and not trend_findings:
        notes.append("fewer than two valid in-window values for trends")
    status = "OK" if findings else "NO_FINDINGS"
    return NodeOutput("vitals", status, findings, notes)
