"""Strictly prior admission, ED-stay, diagnosis, and medication evidence."""

from __future__ import annotations

from .evidence import make_evidence
from .intake import EncounterContext
from .schemas import NodeOutput


def run(context: EncounterContext) -> NodeOutput:
    findings = []
    for row in context.prior_admissions:
        findings.append(
            make_evidence(
                row["source_table"],
                row["source_id"],
                row["time"],
                "prior_admission",
                1,
                flag="HISTORY",
            )
        )
    for row in context.prior_ed_stays:
        findings.append(
            make_evidence(
                row["source_table"],
                row["source_id"],
                row["time"],
                "prior_ed_stay",
                1,
                flag="HISTORY",
            )
        )
    for row in context.prior_diagnoses:
        category = row["values"].get("category")
        if not isinstance(category, str):
            continue
        findings.append(
            make_evidence(
                row["source_table"],
                row["source_id"],
                row["time"],
                f"prior_dx_{category.lower()}",
                category,
                flag="HISTORY",
            )
        )
    for row in context.prior_meds:
        feature_column = row["values"].get("feature_column")
        class_label = row["values"].get("etcdescription")
        if not isinstance(feature_column, str) or not isinstance(class_label, str):
            continue
        findings.append(
            make_evidence(
                row["source_table"],
                row["source_id"],
                row["time"],
                feature_column,
                class_label,
                flag="HISTORY",
            )
        )
    notes = []
    if not context.prior_admissions:
        notes.append("no strictly prior admissions")
    if not context.prior_ed_stays:
        notes.append("no strictly prior ED stays")
    if not context.prior_diagnoses:
        notes.append("no strictly prior diagnosis rows")
    if not context.prior_meds:
        notes.append("no strictly prior mapped home-med classes")
    return NodeOutput("history", "OK" if findings else "NO_FINDINGS", findings, notes)
