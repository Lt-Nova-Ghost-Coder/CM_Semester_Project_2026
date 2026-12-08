"""Stable evidence IDs and basic source re-matching."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import pandas as pd

from .intake import EncounterContext
from .schemas import EvidenceItem


def _json_value(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (bool, int, float, str)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    return str(value)


def make_evidence(
    source_table: str,
    source_id: str,
    time: str | None,
    item: str,
    value: Any,
    unit: str | None = None,
    flag: str | None = None,
    offset_start: int | None = None,
    offset_end: int | None = None,
    *,
    available_time: str | None = None,
    item_id: int | None = None,
    reference_range_lower: float | None = None,
    reference_range_upper: float | None = None,
    provenance: str | None = None,
) -> EvidenceItem:
    fingerprint = json.dumps(
        [
            source_table,
            source_id,
            time,
            item,
            _json_value(value),
            flag,
            offset_start,
            offset_end,
            available_time,
            item_id,
            reference_range_lower,
            reference_range_upper,
            provenance,
        ],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    evidence_id = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:20]
    return EvidenceItem(
        evidence_id=evidence_id,
        source_table=source_table,
        source_id=source_id,
        time=time,
        item=item,
        value=_json_value(value),
        unit=unit,
        flag=flag,
        offset_start=offset_start,
        offset_end=offset_end,
        available_time=available_time,
        item_id=item_id,
        reference_range_lower=reference_range_lower,
        reference_range_upper=reference_range_upper,
        provenance=provenance,
    )


def evidence_matches_source(
    evidence: EvidenceItem,
    context: EncounterContext,
) -> bool:
    row = context.source_rows.get((evidence.source_table, evidence.source_id))
    if row is None:
        if evidence.item.endswith("_trend"):
            return _trend_matches(evidence, context)
        if evidence.source_table == "availability":
            return evidence.flag == "MISSING" and evidence.time is None
        return False
    if evidence.time != row.get("time"):
        return False
    values = row.get("values", {})
    if evidence.source_table == "triage" or evidence.source_table == "vitalsign":
        if evidence.item == "complaint_concept":
            text = values.get("chiefcomplaint")
            if not isinstance(text, str):
                return False
            from .text import parse_text

            return any(
                concept == evidence.value
                and start == evidence.offset_start
                and end == evidence.offset_end
                and flag == evidence.flag
                for concept, start, end, flag in parse_text(text)
            )
        field = {
            "temp_f": "temperature",
            "hr": "heartrate",
            "rr": "resprate",
            "spo2": "o2sat",
            "sbp": "sbp",
            "dbp": "dbp",
        }.get(evidence.item)
        if field:
            raw = values.get(field)
            from .vitals import clean_value

            cleaned = clean_value(field, raw)
            if cleaned is None:
                return evidence.flag == "INVALID" and evidence.value is None
            return evidence.value is not None and abs(cleaned - float(evidence.value)) < 1e-6
        if evidence.item == "shock_index":
            hr = values.get("heartrate")
            sbp = values.get("sbp")
            if hr is None or sbp is None or pd.isna(hr) or pd.isna(sbp) or float(sbp) <= 0:
                return False
            return abs(float(hr) / float(sbp) - float(evidence.value)) < 1e-6
    if evidence.source_table == "labevents":
        if evidence.item_id is None or evidence.available_time is None:
            return False
        if int(values.get("itemid", -1)) != evidence.item_id:
            return False
        numeric_value = _json_value(values.get("valuenum"))
        if numeric_value is None or evidence.value is None:
            return False
        if abs(float(numeric_value) - float(evidence.value)) >= 1e-9:
            return False
        if _iso_value(values.get("storetime")) != evidence.available_time:
            return False
        if values.get("valueuom") != evidence.unit:
            return False
        if _json_value(values.get("ref_range_lower")) != evidence.reference_range_lower:
            return False
        if _json_value(values.get("ref_range_upper")) != evidence.reference_range_upper:
            return False
        return evidence.provenance == "processed_labevents"
    if evidence.source_table == "synthetic_labevents":
        if evidence.provenance != "synthetic_fixture":
            return False
        return (
            evidence.available_time is not None
            and evidence.item_id is not None
            and _json_value(values.get("valuenum")) == _json_value(evidence.value)
            and _iso_value(values.get("charttime")) == evidence.time
            and _iso_value(values.get("storetime")) == evidence.available_time
        )
    if evidence.item.startswith("prior_dx_"):
        return evidence.value == values.get("category")
    if evidence.item.startswith("home_med_class_"):
        return (
            evidence.item == values.get("feature_column")
            and evidence.value == values.get("etcdescription")
        )
    if evidence.item == "prior_admission":
        return evidence.source_table == "admissions"
    if evidence.item == "prior_ed_stay":
        return evidence.source_table == "edstays"
    return True


def _iso_value(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).to_pydatetime().isoformat()


def _trend_matches(evidence: EvidenceItem, context: EncounterContext) -> bool:
    parts = evidence.source_id.split("|", 2)
    if len(parts) != 3 or parts[0] != "trend":
        return False
    _, first_id, last_id = parts
    first = context.source_rows.get(("vitalsign", first_id))
    last = context.source_rows.get(("vitalsign", last_id))
    if first is None or last is None or evidence.time != last.get("time"):
        return False
    field = {
        "temperature_trend": "temperature",
        "heartrate_trend": "heartrate",
        "resprate_trend": "resprate",
        "o2sat_trend": "o2sat",
        "sbp_trend": "sbp",
        "dbp_trend": "dbp",
    }.get(evidence.item)
    if field is None:
        return False
    first_value = first.get("values", {}).get(field)
    last_value = last.get("values", {}).get(field)
    if first_value is None or last_value is None:
        return False
    first_numeric, last_numeric = float(first_value), float(last_value)
    if field == "temperature":
        if first_numeric < 45:
            first_numeric = first_numeric * 9.0 / 5.0 + 32.0
        if last_numeric < 45:
            last_numeric = last_numeric * 9.0 / 5.0 + 32.0
    return abs(last_numeric - first_numeric - float(evidence.value)) < 1e-6
