"""Provenance, timeline, missingness, consistency, and uncertainty checks."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
import math
from typing import Any

from . import labs
from .evidence import evidence_matches_source
from .intake import EncounterContext
from .schemas import Candidate, Claim, EvidenceItem, NodeOutput


HISTORY_TABLES = {"admissions", "edstays", "diagnoses_icd", "medrecon"}


@dataclass
class VerificationOutcome:
    kept_claims: list[Claim]
    downgraded_claims: list[dict[str, Any]]
    rejected_claims: list[dict[str, Any]]
    verification_status: str
    caveats: list[str]
    uncertainty_notes: list[str]
    check_requests: list[str]
    timeline_violation_count: int


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed.replace(tzinfo=None) if parsed.tzinfo else parsed


def _binary_feature(context: EncounterContext, name: str) -> int | None:
    try:
        value = float(context.features.get(name))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value not in {0.0, 1.0}:
        return None
    return int(value)


def _prediction_metadata(node: NodeOutput | None) -> dict[str, str]:
    if node is None:
        return {}
    return {
        key: value
        for note in node.notes
        if "=" in note
        for key, value in [note.split("=", 1)]
    }


def _lab_evidence_errors(
    context: EncounterContext,
    lab_output: NodeOutput,
    findings: list[EvidenceItem],
) -> list[str]:
    errors = []
    cutoff = min(
        context.cutoff_time,
        context.intime + timedelta(hours=2),
    )
    expected_by_id = {itemid: test for test, itemid in labs.TEST_ITEMIDS.items()}
    lab_findings = [
        item
        for item in findings
        if item.source_table in {"labevents", "synthetic_labevents"}
    ]
    if lab_output.status in {"AVAILABLE", "SYNTHETIC_AVAILABLE"} and not lab_findings:
        errors.append("available laboratory status has no evidence")
    if lab_output.status not in {"AVAILABLE", "SYNTHETIC_AVAILABLE"} and lab_findings:
        errors.append("unavailable laboratory status contains results")
    tests: set[str] = set()
    first_values: dict[str, float] = {}
    for evidence in lab_findings:
        if evidence.item_id not in expected_by_id:
            errors.append("laboratory evidence uses an unapproved item ID")
            continue
        test = expected_by_id[evidence.item_id]
        if test == "troponin_i":
            errors.append("Troponin I is unsupported model evidence")
        try:
            measured = _parse_time(evidence.time or "")
            available = _parse_time(evidence.available_time or "")
        except ValueError:
            errors.append("laboratory measurement or result time is invalid")
            continue
        if (
            measured < context.intime
            or measured > cutoff
            or available < measured
            or available > cutoff
            or (context.outtime is not None and measured > context.outtime)
        ):
            errors.append("laboratory evidence violates measurement/result cutoff")
        if not evidence_matches_source(evidence, context):
            errors.append("laboratory evidence does not match its provenance")
        if not isinstance(evidence.value, (int, float)) or not math.isfinite(
            float(evidence.value)
        ):
            errors.append("laboratory evidence value is not finite")
            continue
        lower = evidence.reference_range_lower
        upper = evidence.reference_range_upper
        valid_range = (
            lower is not None
            and upper is not None
            and math.isfinite(float(lower))
            and math.isfinite(float(upper))
            and float(lower) <= float(upper)
        )
        expected_flag = None
        if valid_range:
            expected_flag = (
                "BELOW_REFERENCE_RANGE"
                if float(evidence.value) < float(lower)
                else "ABOVE_REFERENCE_RANGE"
                if float(evidence.value) > float(upper)
                else "WITHIN_REFERENCE_RANGE"
            )
        if evidence.flag != expected_flag:
            errors.append("laboratory reference-range status is inconsistent")
        tests.add(test)
        first_values.setdefault(test, float(evidence.value))

    if lab_output.status in {"AVAILABLE", "SYNTHETIC_AVAILABLE"}:
        expected_count = len(tests)
        metadata_count = next(
            (
                int(note.rsplit(":", 1)[1])
                for note in lab_output.notes
                if note.startswith("available laboratory tests:")
                and note.rsplit(":", 1)[1].strip().isdigit()
            ),
            expected_count,
        )
        if metadata_count != expected_count:
            errors.append("reported available laboratory test count is inconsistent")
        if _binary_feature(context, "lab_any_present") != 1:
            errors.append("laboratory evidence is inconsistent with lab_any_present")
        try:
            feature_test_count = float(context.features.get("lab_tests_available"))
        except (TypeError, ValueError):
            feature_test_count = float("nan")
        if (
            not math.isfinite(feature_test_count)
            or feature_test_count != expected_count
        ):
            errors.append("laboratory evidence is inconsistent with lab_tests_available")
        for test in labs.TEST_ITEMIDS:
            present = _binary_feature(context, f"lab_{test}_present")
            if present != int(test in tests):
                errors.append("laboratory evidence is inconsistent with per-test availability")
            value = context.features.get(f"lab_{test}_first")
            try:
                feature_value = float(value)
            except (TypeError, ValueError):
                feature_value = float("nan")
            expected_value = first_values.get(test, float("nan"))
            if not (
                (math.isnan(feature_value) and math.isnan(expected_value))
                or (
                    math.isfinite(feature_value)
                    and math.isfinite(expected_value)
                    and math.isclose(feature_value, expected_value, rel_tol=1e-9, abs_tol=1e-9)
                )
            ):
                errors.append("laboratory evidence is inconsistent with model numeric input")
    return list(dict.fromkeys(errors))


def verify_claims(
    context: EncounterContext,
    claims: list[Claim],
    findings: list[EvidenceItem],
    candidates: list[Candidate],
    node_outputs: list[NodeOutput],
) -> VerificationOutcome:
    evidence_by_id = {evidence.evidence_id: evidence for evidence in findings}
    kept: list[Claim] = []
    downgraded: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    caveats: list[str] = []
    uncertainty_notes: list[str] = []
    timeline_violations = 0
    labs_output = next(
        (output for output in node_outputs if output.node == "labs"), None
    )
    prediction_output = next(
        (output for output in node_outputs if output.node == "prediction"), None
    )
    prediction_metadata = _prediction_metadata(prediction_output)
    if labs_output is None:
        pass
    else:
        if labs_output.status == "SOURCE_UNAVAILABLE":
            caveats.append("LAB_SOURCE_UNAVAILABLE")
        elif labs_output.status == "ERROR":
            caveats.append("LAB_PROCESSING_ERROR")
        lab_errors = _lab_evidence_errors(context, labs_output, findings)
        if lab_errors:
            caveats.append("LAB_EVIDENCE_VERIFICATION_FAILED")
            uncertainty_notes.extend(lab_errors)

    selected_model = prediction_metadata.get("selected_model")
    availability_flag = _binary_feature(context, "lab_any_present")
    if labs_output is not None and availability_flag is None:
        caveats.append("INVALID_LAB_AVAILABILITY_FEATURE")
        uncertainty_notes.append("lab_any_present is not a finite binary value")
    lab_available = (
        labs_output is not None
        and labs_output.status in {"AVAILABLE", "SYNTHETIC_AVAILABLE"}
        and availability_flag == 1
    )
    expected_model = "S4" if lab_available else "S3"
    fallback = prediction_metadata.get("workflow_status") == "DEGRADED"
    if fallback:
        caveats.append("MODEL_ROUTING_DEGRADED")
        uncertainty_notes.append("prediction used a degraded model-routing fallback")
    if selected_model and selected_model != expected_model:
        valid_error_fallback = (
            selected_model == "S3"
            and fallback
            and prediction_metadata.get("fallback_reason") is not None
        )
        if not valid_error_fallback:
            caveats.append("MODEL_SELECTION_MISMATCH")
    if (
        labs_output is not None
        and labs_output.status in {"ERROR", "SOURCE_UNAVAILABLE"}
        and (selected_model != "S3" or not fallback)
    ):
        caveats.append("DEGRADED_LAB_FALLBACK_NOT_REPORTED")
    if prediction_metadata.get("feature_manifest_alignment") not in {
        None,
        "verified",
    }:
        caveats.append("FEATURE_MANIFEST_MISALIGNED")
    if prediction_metadata.get("probabilities_valid") not in {None, "true"}:
        caveats.append("INVALID_PREDICTION_PROBABILITIES")

    class_order = (
        "NEURO",
        "CARDIAC_CIRC",
        "RESPIRATORY",
        "GI_ABDOMINAL",
        "INFECTION_FEVER",
        "GU_RENAL",
        "MSK",
        "INJURY",
        "PSYCH_SUBSTANCE",
        "METABOLIC_ENDO_HEME",
        "OTHER",
    )
    scores = [candidate.model_score for candidate in candidates]
    if (
        not candidates
        or any(candidate.label not in class_order for candidate in candidates)
        or len({candidate.label for candidate in candidates}) != len(candidates)
        or any(not math.isfinite(float(score)) or not 0 <= float(score) <= 1 for score in scores)
        or any(scores[index] < scores[index + 1] for index in range(len(scores) - 1))
    ):
        caveats.append("INVALID_PREDICTION_OUTPUT")
    expected_prefix = "lightgbm-S4-" if selected_model == "S4" else "lightgbm-S3-"
    version = prediction_metadata.get("model_artifact_version")
    if version and not version.startswith(expected_prefix):
        caveats.append("MODEL_VERSION_MISMATCH")

    for evidence in findings:
        if evidence.time is None:
            continue
        event_time = _parse_time(evidence.time)
        if event_time > context.cutoff_time:
            timeline_violations += 1
        if evidence.source_table in HISTORY_TABLES and event_time >= context.intime:
            timeline_violations += 1

    for claim in claims:
        if not claim.evidence_ids:
            rejected.append(
                {
                    "claim": claim,
                    "check": "provenance",
                    "reason": "claim has no evidence IDs",
                }
            )
            continue
        missing_ids = [identifier for identifier in claim.evidence_ids if identifier not in evidence_by_id]
        if missing_ids:
            rejected.append(
                {
                    "claim": claim,
                    "check": "provenance",
                    "reason": "claim references unknown evidence",
                }
            )
            continue
        cited = [evidence_by_id[identifier] for identifier in claim.evidence_ids]
        invalid_timeline = False
        invalid_source = False
        for evidence in cited:
            if evidence.time is not None:
                event_time = _parse_time(evidence.time)
                if event_time > context.cutoff_time:
                    invalid_timeline = True
                if (
                    evidence.source_table in HISTORY_TABLES
                    and event_time >= context.intime
                ):
                    invalid_timeline = True
            if not evidence_matches_source(evidence, context):
                invalid_source = True
        if invalid_timeline:
            rejected.append(
                {
                    "claim": claim,
                    "check": "timeline",
                    "reason": "evidence violates time boundary",
                }
            )
            continue
        if invalid_source:
            rejected.append(
                {
                    "claim": claim,
                    "check": "provenance",
                    "reason": "evidence did not match source row",
                }
            )
            continue
        missing_support = any(
            item.flag in {"MISSING", "INVALID"} for item in cited
        )
        negated_support = claim.kind == "support" and any(
            item.flag == "NEGATED" for item in cited
        )
        implausible_discordance = claim.kind == "implausible_discordance"
        if missing_support and claim.kind not in {"missing", "note"}:
            rejected.append(
                {
                    "claim": claim,
                    "check": "missing-input",
                    "reason": "missing or invalid input cannot be normal evidence",
                }
            )
            continue
        if negated_support or implausible_discordance:
            reason = (
                "negated complaint concept cannot support a candidate"
                if negated_support
                else (
                    "Change exceeds the screening rate limit; may be a "
                    "measurement error or the effect of treatment; shown as a "
                    "note, not as an error."
                )
            )
            downgraded.append(
                {
                    "claim": replace(claim, kind="note"),
                    "original_kind": claim.kind,
                    "check": "cross-source consistency",
                    "reason": reason,
                }
            )
            caveats.append(reason)
            continue
        kept.append(claim)

    if (
        labs_output is None
        or labs_output.status
        in {"NOT_AVAILABLE", "NO_USABLE_EVIDENCE", "SOURCE_UNAVAILABLE", "ERROR"}
        or not labs_output.findings
    ):
        caveats.append("NO_LABS")
    if not context.vitals_rows:
        caveats.append("NO_VITALS_IN_WINDOW")
    if not context.triage_rows:
        caveats.append("NO_COMPLAINT_CONCEPTS")
    elif not any(evidence.item == "complaint_concept" for evidence in findings):
        caveats.append("NO_COMPLAINT_CONCEPTS")
    if any(
        entry["claim"].kind == "implausible_discordance"
        for entry in downgraded
    ):
        caveats.append("IMPLAUSIBLE_DISCORDANCE")
    if any(
        entry["reason"] == "negated complaint concept cannot support a candidate"
        for entry in downgraded
    ):
        caveats.append("NEGATED_CONCEPT_NOT_SUPPORTING")
    if rejected:
        caveats.append("CLAIMS_REJECTED")

    check_requests = []
    text_output = next((output for output in node_outputs if output.node == "text"), None)
    if text_output and "uncertain concepts present" in text_output.notes:
        check_requests.append("re-parse complaint negation")
    vitals_output = next((output for output in node_outputs if output.node == "vitals"), None)
    if (
        vitals_output
        and len(context.vitals_rows) >= 2
        and "fewer than two valid in-window values for trends" in vitals_output.notes
    ):
        check_requests.append("re-check vitals trend")

    if candidates:
        top_score = candidates[0].model_score
        margin = top_score - (candidates[1].model_score if len(candidates) > 1 else 0.0)
        if top_score < 0.35:
            uncertainty_notes.append("top model score is below 0.35")
        if margin < 0.05:
            uncertainty_notes.append("top-two model score margin is below 0.05")
    else:
        top_score, margin = 0.0, 0.0
        uncertainty_notes.append("no model candidates available")
    if top_score < 0.35 or margin < 0.05 or not candidates:
        status = "LOW_CONFIDENCE"
    elif caveats or downgraded or rejected:
        status = "VERIFIED_WITH_CAVEATS"
    else:
        status = "VERIFIED"
    return VerificationOutcome(
        kept_claims=kept,
        downgraded_claims=downgraded,
        rejected_claims=rejected,
        verification_status=status,
        caveats=list(dict.fromkeys(caveats)),
        uncertainty_notes=list(dict.fromkeys(uncertainty_notes)),
        check_requests=check_requests,
        timeline_violation_count=timeline_violations,
    )
