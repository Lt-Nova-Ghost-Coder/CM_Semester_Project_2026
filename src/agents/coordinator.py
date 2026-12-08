"""Rule-table coordination of model candidates and cited evidence."""

from __future__ import annotations

import hashlib
import math
from datetime import datetime
from typing import Iterable

from .evidence import make_evidence
from .history import run as run_history
from .intake import EncounterContext
from .schemas import Candidate, Claim, EvidenceItem, NodeOutput
from .text import CONCEPT_CATEGORIES
from .vitals import run as run_vitals


WORKFLOW_VERSION = "fixed-graph-v2-s4-routing"
RULE_TABLE = {
    "NEURO": {
        "supports": (
            "headache, dizziness, syncope, seizure, weakness, altered mental status",
            "prior_dx_neuro",
        ),
        "opposes": ("no specific normal vital sign is an exclusion",),
        "missing": ("neurologic examination and imaging are not loaded",),
    },
    "CARDIAC_CIRC": {
        "supports": ("chest pain, palpitations, syncope", "high/low heart rate", "high shock index"),
        "opposes": ("no specific normal vital sign is an exclusion",),
        "missing": ("ECG is not loaded",),
    },
    "RESPIRATORY": {
        "supports": (
            "low SpO2, high respiratory rate",
            "dyspnea or cough complaint",
            "prior_dx_respiratory",
            "asthma/COPD inhaler medication class",
        ),
        "opposes": ("normal SpO2 and respiratory rate are weak counter-evidence"),
        "missing": ("chest imaging is not loaded",),
    },
    "GI_ABDOMINAL": {
        "supports": (
            "abdominal pain, vomiting, nausea, diarrhea complaint",
            "prior_dx_gi_abdominal",
        ),
        "opposes": ("normal observations do not exclude abdominal disease",),
        "missing": ("abdominal examination and imaging are not loaded",),
    },
    "INFECTION_FEVER": {
        "supports": ("fever complaint, high temperature", "prior_dx_infection_fever"),
        "opposes": ("normal temperature weakly opposes fever, not infection"),
        "missing": ("cultures are not loaded",),
    },
    "GU_RENAL": {
        "supports": ("dysuria complaint", "prior_dx_gu_renal"),
        "opposes": ("no specific normal vital sign is an exclusion",),
        "missing": ("urinalysis is not loaded",),
    },
    "MSK": {
        "supports": ("back pain complaint", "prior_dx_msk"),
        "opposes": ("no specific normal vital sign is an exclusion",),
        "missing": ("musculoskeletal examination and imaging are not loaded",),
    },
    "INJURY": {
        "supports": ("injury, fall, or laceration complaint", "prior_dx_injury"),
        "opposes": ("absence of a complaint is not counter-evidence",),
        "missing": ("injury examination and imaging are not loaded",),
    },
    "PSYCH_SUBSTANCE": {
        "supports": (
            "alcohol, depression, or suicidal-ideation complaint",
            "prior_dx_psych_substance",
        ),
        "opposes": ("absence of a complaint is not counter-evidence",),
        "missing": ("behavioral-health assessment is not loaded",),
    },
    "METABOLIC_ENDO_HEME": {
        "supports": ("prior_dx_metabolic_endo_heme", "diabetes medication class"),
        "opposes": ("normal vital signs do not exclude metabolic disease",),
        "missing": (),
    },
    "OTHER": {
        "supports": ("prior_dx_other",),
        "opposes": ("no specific observation excludes this broad category",),
        "missing": ("diagnostic work-up is unavailable",),
    },
}
DISCORDANCE_FIELDS = {
    "temp_f": ("°F", 3.0),
    "hr": ("bpm", 60.0),
    "rr": ("breaths/min", 20.0),
    "spo2": ("%", 15.0),
    "sbp": ("mmHg", 60.0),
}


def _time_key(value: str | None) -> datetime:
    if value is None:
        return datetime.min
    parsed = datetime.fromisoformat(value)
    return parsed.replace(tzinfo=None) if parsed.tzinfo else parsed


def _valid_observation(evidence: EvidenceItem) -> bool:
    if evidence.flag in {None, "INVALID", "MISSING"} or evidence.value is None:
        return False
    try:
        return math.isfinite(float(evidence.value))
    except (TypeError, ValueError):
        return False


def _implausible_limit(item: str, elapsed_minutes: float) -> float:
    per_30_minutes = DISCORDANCE_FIELDS[item][1]
    return per_30_minutes * max(elapsed_minutes, 1.0) / 30.0


def _claim_id(category: str, kind: str, evidence_ids: Iterable[str], suffix: str) -> str:
    source = "|".join((category, kind, suffix, *sorted(evidence_ids)))
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


def _is_support(category: str, evidence: EvidenceItem) -> bool:
    if evidence.flag in {"NEGATED", "UNCERTAIN", "INVALID", "MISSING"}:
        return False
    if evidence.item == "complaint_concept":
        return (
            evidence.flag == "PRESENT"
            and category in CONCEPT_CATEGORIES.get(str(evidence.value), ())
        )
    if evidence.item == f"prior_dx_{category.lower()}":
        return True
    if category == "RESPIRATORY" and evidence.item == "spo2" and evidence.flag == "LOW":
        return True
    if category == "RESPIRATORY" and evidence.item == "rr" and evidence.flag == "HIGH":
        return True
    if category == "CARDIAC_CIRC" and evidence.item == "shock_index" and evidence.flag == "HIGH":
        return True
    if category == "CARDIAC_CIRC" and evidence.item == "hr" and evidence.flag in {"HIGH", "LOW"}:
        return True
    if category == "INFECTION_FEVER" and evidence.item == "temp_f" and evidence.flag == "HIGH":
        return True
    if evidence.item.startswith("home_med_class_"):
        label = str(evidence.value).lower()
        if category == "RESPIRATORY":
            return "asthma" in label or "copd" in label or "inhal" in label
        if category == "METABOLIC_ENDO_HEME":
            return "diabetes" in label or "insulin" in label
        if category == "PSYCH_SUBSTANCE":
            return any(term in label for term in ("antidepress", "benzodiazepine", "antianxiety"))
    return False


def _is_opposition(category: str, evidence: EvidenceItem) -> bool:
    if evidence.flag != "NORMAL":
        return False
    return (
        category == "RESPIRATORY" and evidence.item in {"spo2", "rr"}
    ) or (
        category == "INFECTION_FEVER" and evidence.item == "temp_f"
    )


def _availability_evidence(
    context: EncounterContext,
    item: str,
    source_id: str,
    description: str,
) -> EvidenceItem:
    return make_evidence(
        "availability",
        source_id,
        None,
        item,
        description,
        flag="MISSING",
    )


def _laboratory_explanation_evidence(
    group: str,
    findings: list[EvidenceItem],
    context: EncounterContext,
) -> list[EvidenceItem]:
    if ": " not in group:
        return []
    feature_type, label = group.split(": ", 1)
    lab_findings = [
        item
        for item in findings
        if item.source_table in {"labevents", "synthetic_labevents"}
    ]
    if label in {"any test", "test count"}:
        by_item: dict[str, EvidenceItem] = {}
        for item in lab_findings:
            by_item.setdefault(item.item, item)
        return list(by_item.values())
    matched = [
        item for item in lab_findings if item.item.casefold() == label.casefold()
    ]
    if feature_type == "laboratory value":
        feature_name = f"lab_{label.lower().replace(' ', '_')}_first"
        value = context.features.get(feature_name)
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return []
        matched = [
            item
            for item in matched
            if isinstance(item.value, (int, float))
            and math.isclose(float(item.value), numeric_value, rel_tol=1e-9, abs_tol=1e-9)
        ]
    return matched[:1]


def coordinate(
    context: EncounterContext,
    node_outputs: list[NodeOutput],
    candidates: list[Candidate],
    top_groups: dict[str, float],
) -> tuple[list[NodeOutput], list[Claim]]:
    all_findings = [
        evidence
        for output in node_outputs
        for evidence in output.findings
    ]
    extra_availability: list[EvidenceItem] = []
    gaps = []
    lab_output = next((item for item in node_outputs if item.node == "labs"), None)
    if lab_output is None:
        extra_availability.append(
            _availability_evidence(
                context, "lab_features", "lab_features.parquet", "not_run"
            )
        )
        gaps.append(("lab_features", "laboratory node was not run"))
    elif lab_output.status in {
        "NO_USABLE_EVIDENCE",
        "SOURCE_UNAVAILABLE",
        "ERROR",
        "NOT_AVAILABLE",
    }:
        detail = {
            "NO_USABLE_EVIDENCE": "no usable laboratory evidence by the cutoff",
            "SOURCE_UNAVAILABLE": "laboratory source unavailable",
            "ERROR": "laboratory processing failed; S3 fallback is degraded",
            "NOT_AVAILABLE": "laboratory source unavailable",
        }[lab_output.status]
        extra_availability.append(
            _availability_evidence(
                context, "lab_features", f"lab_features:{lab_output.status}", detail
            )
        )
        gaps.append(("lab_features", detail))
    if not context.vitals_rows:
        extra_availability.append(
            _availability_evidence(
                context,
                "vitalsign",
                f"vitalsign.parquet:{context.stay_id}",
                "no_rows_in_window",
            )
        )
        gaps.append(("vitalsign", "no vitals in window"))
    if not context.triage_rows:
        extra_availability.append(
            _availability_evidence(
                context,
                "triage",
                f"triage.parquet:{context.stay_id}",
                "not_available",
            )
        )
        gaps.append(("triage", "triage missing"))
    elif not context.triage_rows[0]["values"].get("chiefcomplaint"):
        extra_availability.append(
            _availability_evidence(
                context,
                "chiefcomplaint",
                f"triage.parquet:{context.stay_id}",
                "not_available",
            )
        )
        gaps.append(("chiefcomplaint", "chief complaint missing"))
    coordinator_output = NodeOutput(
        "coordinator",
        "OK",
        extra_availability,
        [f"{name}: {detail}" for name, detail in gaps],
    )
    outputs = node_outputs + [coordinator_output]
    all_findings.extend(extra_availability)
    claims: list[Claim] = []
    for candidate in candidates:
        rules = RULE_TABLE[candidate.label]
        support_ids: list[str] = []
        opposing_ids: list[str] = []
        note_ids: list[str] = []
        for evidence in all_findings:
            if _is_support(candidate.label, evidence):
                claim = Claim(
                    claim_id=_claim_id(candidate.label, "support", [evidence.evidence_id], evidence.item),
                    text=f"{candidate.label} has supporting evidence: {evidence.item}.",
                    evidence_ids=[evidence.evidence_id],
                    kind="support",
                )
                claims.append(claim)
                support_ids.append(claim.claim_id)
            elif _is_opposition(candidate.label, evidence):
                claim = Claim(
                    claim_id=_claim_id(candidate.label, "oppose", [evidence.evidence_id], evidence.item),
                    text=f"{candidate.label} has weak counter-evidence: normal {evidence.item}.",
                    evidence_ids=[evidence.evidence_id],
                    kind="oppose",
                )
                claims.append(claim)
                opposing_ids.append(claim.claim_id)
            elif evidence.source_table in {"labevents", "synthetic_labevents"}:
                unit = f" {evidence.unit}" if evidence.unit else ""
                claim = Claim(
                    claim_id=_claim_id(
                        candidate.label,
                        "note",
                        [evidence.evidence_id],
                        "laboratory-measurement",
                    ),
                    text=(
                        f"Recorded laboratory measurement: {evidence.item} "
                        f"{evidence.value}{unit}; linked evidence only, not "
                        "diagnosis-specific support."
                    ),
                    evidence_ids=[evidence.evidence_id],
                    kind="note",
                )
                claims.append(claim)
                note_ids.append(claim.claim_id)
            elif (
                evidence.item == "complaint_concept"
                and candidate.label in CONCEPT_CATEGORIES.get(str(evidence.value), ())
                and evidence.flag in {"NEGATED", "UNCERTAIN"}
            ):
                claim = Claim(
                    claim_id=_claim_id(candidate.label, "note", [evidence.evidence_id], evidence.flag or ""),
                    text=f"{evidence.value} is {evidence.flag.lower()} in the complaint and is not positive support.",
                    evidence_ids=[evidence.evidence_id],
                    kind="note",
                )
                claims.append(claim)
                opposing_ids.append(claim.claim_id)
        for gap_name, gap_text in gaps:
            availability = next(
                item for item in extra_availability if item.item == gap_name
            )
            claim = Claim(
                claim_id=_claim_id(candidate.label, "missing", [availability.evidence_id], gap_name),
                text=f"{gap_text}; this source cannot support or oppose {candidate.label}.",
                evidence_ids=[availability.evidence_id],
                kind="missing",
            )
            claims.append(claim)
            opposing_ids.append(claim.claim_id)
        for index, missing_description in enumerate(rules["missing"]):
            item_name = f"rule_missing_{candidate.label.lower()}_{index + 1}"
            missing_evidence = _availability_evidence(
                context,
                item_name,
                f"not_loaded:{candidate.label}:{index + 1}",
                missing_description,
            )
            coordinator_output.findings.append(missing_evidence)
            claims.append(
                Claim(
                    claim_id=_claim_id(
                        candidate.label,
                        "missing",
                        [missing_evidence.evidence_id],
                        item_name,
                    ),
                    text=(
                        f"{missing_description}; this input cannot support or oppose "
                        f"{candidate.label}."
                    ),
                    evidence_ids=[missing_evidence.evidence_id],
                    kind="missing",
                )
            )
            opposing_ids.append(claims[-1].claim_id)
        candidate.supporting_claims = support_ids
        candidate.opposing_or_missing_claims = opposing_ids + note_ids

    for item in DISCORDANCE_FIELDS:
        triage_flags = [
            evidence for evidence in all_findings
            if evidence.source_table == "triage" and evidence.item == item
        ]
        window_flags = [
            evidence for evidence in all_findings
            if evidence.source_table == "vitalsign" and evidence.item == item
        ]
        comparable_pairs = []
        not_comparable = 0
        if not triage_flags or not window_flags:
            not_comparable = 1
        else:
            for triage in triage_flags:
                for window in window_flags:
                    if (
                        not _valid_observation(triage)
                        or not _valid_observation(window)
                        or triage.unit != window.unit
                    ):
                        not_comparable += 1
                        continue
                    if triage.flag != window.flag:
                        comparable_pairs.append((triage, window))
        if not_comparable:
            coordinator_output.notes.append(
                f"not_comparable:{item}:{not_comparable}"
            )
        if comparable_pairs:
            triage, window = max(
                comparable_pairs,
                key=lambda pair: (_time_key(pair[1].time), pair[1].source_id),
            )
            value_difference = abs(float(triage.value) - float(window.value))
            elapsed_minutes = (
                _time_key(window.time) - _time_key(triage.time)
            ).total_seconds() / 60.0
            kind = (
                "implausible_discordance"
                if value_difference > _implausible_limit(item, elapsed_minutes)
                else "change_over_time"
            )
            unit = DISCORDANCE_FIELDS[item][0]
            suffix = (
                f"change exceeds the screening rate limit"
                if kind == "implausible_discordance"
                else "may reflect clinical change or treatment; not an inconsistency"
            )
            cited = [triage.evidence_id, window.evidence_id]
            claims.append(
                Claim(
                    claim_id=_claim_id("all", kind, cited, item),
                    text=(
                        f"Triage {item} {triage.value} {unit} ({triage.flag}) at "
                        f"{triage.time}; in-window {item} {window.value} {unit} "
                        f"({window.flag}) at {window.time}; {suffix}."
                    ),
                    evidence_ids=cited,
                    kind=kind,
                )
            )
    temperatures = [
        evidence for evidence in all_findings
        if evidence.item == "temp_f"
    ]
    fever_mentions = [
        evidence for evidence in all_findings
        if evidence.item == "complaint_concept"
        and evidence.value == "fever"
        and evidence.flag == "PRESENT"
    ]
    normal_temperatures = [
        item
        for item in temperatures
        if item.flag == "NORMAL" and _valid_observation(item)
    ]
    if fever_mentions and normal_temperatures:
        concept = fever_mentions[0]
        temperature = max(
            normal_temperatures,
            key=lambda item: (_time_key(item.time), item.source_id),
        )
        cited = [concept.evidence_id, temperature.evidence_id]
        claims.append(
            Claim(
                claim_id=_claim_id(
                    "INFECTION_FEVER",
                    "complaint_objective_mismatch",
                    cited,
                    "fever_temp",
                ),
                text=(
                    f"Fever complaint concept is present at {concept.time}; "
                    f"recorded temperature is {temperature.value} {temperature.unit} "
                    f"({temperature.flag}) at {temperature.time}; note-only "
                    "complaint/objective mismatch."
                ),
                evidence_ids=cited,
                kind="complaint_objective_mismatch",
            )
        )
    if top_groups:
        coordinator_output.notes.append(
            "top model feature groups: "
            + ", ".join(f"{name}={score:.4f}" for name, score in list(top_groups.items())[:10])
        )
    prediction_output = next(
        (output for output in node_outputs if output.node == "prediction"), None
    )
    selected_model = next(
        (
            note.split("=", 1)[1]
            for note in (prediction_output.notes if prediction_output else [])
            if note.startswith("selected_model=")
        ),
        None,
    )
    if selected_model == "S4":
        for group, score in top_groups.items():
            if not group.startswith(("laboratory value: ", "laboratory availability: ")):
                continue
            cited = _laboratory_explanation_evidence(group, all_findings, context)
            if not cited:
                continue
            evidence_ids = [item.evidence_id for item in cited]
            claim_id = "lab-model-" + _claim_id(
                "S4", "note", evidence_ids, group
            )
            if group.startswith("laboratory value: "):
                evidence = cited[0]
                claim_text = (
                    f"S4 per-encounter attribution magnitude for the {evidence.item} "
                    f"measurement feature is {score:.4f}; the linked input is "
                    f"{evidence.value} {evidence.unit or 'unit not recorded'}. "
                    "This non-directional attribution is not diagnostic evidence or "
                    "a causal claim."
                )
            else:
                claim_text = (
                    f"S4 per-encounter attribution magnitude for {group} is "
                    f"{score:.4f}; linked result evidence confirms the corresponding "
                    "test-availability pattern. This is not diagnostic evidence or "
                    "a causal claim."
                )
            claims.append(
                Claim(
                    claim_id=claim_id,
                    text=claim_text,
                    evidence_ids=evidence_ids,
                    kind="note",
                )
            )
    coordinator_output.notes.extend(
        f"rule table: {candidate.label}; supports={'; '.join(rules['supports'])}; "
        f"opposes={'; '.join(rules['opposes'])}; missing={'; '.join(rules['missing'])}"
        for candidate in candidates[:1]
        for rules in [RULE_TABLE[candidate.label]]
    )
    return outputs, claims
