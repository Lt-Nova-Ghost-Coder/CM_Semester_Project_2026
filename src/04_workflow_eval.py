"""Aggregate-only evaluation of the fixed ED evidence workflow."""

from __future__ import annotations

import copy
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents.evidence import evidence_matches_source, make_evidence  # noqa: E402
from agents.intake import EncounterContext, load_encounters  # noqa: E402
from agents.prediction import (  # noqa: E402
    EXPECTED_CLASSES,
    PredictionResult,
    predict_many,
)
from agents.schemas import Candidate, Claim, EvidenceItem  # noqa: E402
from agents import text as text_module  # noqa: E402
from agents.text import run as run_text  # noqa: E402
from agents.verifier import verify_claims  # noqa: E402
from agents.vitals import run as run_vitals  # noqa: E402
from agents.workflow import run_contexts  # noqa: E402


SEED = 42
VARIANTS = ("single_pass", "workflow_unverified", "workflow_verified")
HISTORY_TABLES = {"admissions", "edstays", "diagnoses_icd", "medrecon"}
RULE_CHECKS = (
    "provenance",
    "timeline",
    "missing-input",
    "cross-source consistency",
    "uncertainty",
)
BLIND_SYSTEMS = ("A", "B")
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")


def _read_stays(data_dir: str) -> pd.DataFrame:
    processed = ROOT / "data" / "processed" / data_dir
    connection = duckdb.connect(database=":memory:")
    try:
        cohort_path = str(processed / "cohort.parquet").replace("'", "''")
        labels_path = str(processed / "labels.parquet").replace("'", "''")
        frame = connection.execute(
            f"""
            SELECT c.stay_id, c.subject_id, c.split, l.category
            FROM read_parquet('{cohort_path}') c
            LEFT JOIN read_parquet('{labels_path}') l USING (stay_id)
            {"WHERE c.split = 'val'" if data_dir == "full" else ""}
            ORDER BY c.stay_id
            """
        ).fetchdf()
        if frame["category"].isna().any():
            raise ValueError(f"{data_dir} cohort contains stays without labels.")
        return frame
    finally:
        connection.close()


def select_stays(data_dir: str, *, full_sample_size: int = 2000) -> pd.DataFrame:
    stays = _read_stays(data_dir)
    if data_dir == "full":
        validation = stays[stays["split"] == "val"].reset_index(drop=True)
        if len(validation) < full_sample_size:
            raise ValueError(
                f"FULL VAL has fewer than {full_sample_size} labelled stays."
            )
        rng = np.random.default_rng(SEED)
        indices = np.sort(
            rng.choice(len(validation), size=full_sample_size, replace=False)
        )
        return validation.iloc[indices].reset_index(drop=True)
    if data_dir != "demo":
        raise ValueError("data_dir must be demo or full.")
    return stays.reset_index(drop=True)


def _complaints(data_dir: str) -> list[tuple[str, str]]:
    processed = ROOT / "data" / "processed" / data_dir
    cohort_path = str(processed / "cohort.parquet").replace("'", "''")
    triage_path = str(processed / "triage.parquet").replace("'", "''")
    labels_path = str(processed / "labels.parquet").replace("'", "''")
    connection = duckdb.connect(database=":memory:")
    try:
        rows = connection.execute(
            f"""
            SELECT t.chiefcomplaint, l.category
            FROM read_parquet('{cohort_path}') c
            JOIN read_parquet('{triage_path}') t USING (stay_id)
            JOIN read_parquet('{labels_path}') l USING (stay_id)
            {"WHERE c.split IN ('train', 'val')" if data_dir == "full" else ""}
            ORDER BY c.stay_id
            """
        ).fetchall()
    finally:
        connection.close()
    return [
        (complaint, str(category))
        for complaint, category in rows
        if isinstance(complaint, str) and complaint.strip()
    ]


def _has_concept(complaint: str) -> bool:
    return bool(text_module.parse_text_v2(complaint))


def _has_v3_concept(complaint: str) -> bool:
    return bool(text_module.parse_text(complaint))


def _category_concept_presence(complaint: str) -> set[str]:
    categories = set()
    for concept, _, _, polarity in text_module.parse_text(complaint):
        if polarity == "PRESENT":
            categories.update(text_module.CONCEPT_CATEGORIES.get(concept, ()))
    return categories


def _category_concept_presence_v2(complaint: str) -> set[str]:
    categories = set()
    for concept, _, _, polarity in text_module.parse_text_v2(complaint):
        if polarity == "PRESENT":
            categories.update(text_module.V2_CONCEPT_CATEGORIES.get(concept, ()))
    return categories


def text_coverage_summary(
    full_complaints: list[tuple[str, str]],
    demo_complaints: list[tuple[str, str]],
) -> dict[str, Any]:
    baseline_full = sum(_has_concept(text) for text, _ in full_complaints)
    baseline_demo = sum(_has_concept(text) for text, _ in demo_complaints)

    def category_coverage(
        rows: list[tuple[str, str]],
        *,
        use_v3: bool,
    ) -> dict[str, float]:
        counts = {category: [0, 0] for category in EXPECTED_CLASSES}
        concept_presence = (
            _category_concept_presence if use_v3 else _category_concept_presence_v2
        )
        for complaint, category in rows:
            counts[category][1] += 1
            if concept_presence(complaint):
                counts[category][0] += 1
        return {
            category: _rate(found, total)
            for category, (found, total) in counts.items()
        }

    baseline_by_category = {
        "full": category_coverage(full_complaints, use_v3=False),
        "demo": category_coverage(demo_complaints, use_v3=False),
    }
    def coverage(
        dataset: str,
        rows: list[tuple[str, str]],
        baseline: int,
    ) -> dict[str, Any]:
        after = sum(_has_v3_concept(text) for text, _ in rows)
        counts = {category: [0, 0] for category in EXPECTED_CLASSES}
        for complaint, category in rows:
            counts[category][1] += 1
            if _category_concept_presence(complaint):
                counts[category][0] += 1
        return {
            "complaints": len(rows),
            "before": _rate(baseline, len(rows)),
            "after": _rate(after, len(rows)),
            "by_category": {
                category: {
                    "with_concept": found,
                    "complaints": denominator,
                    "before": baseline_by_category[dataset][category],
                    "rate": _rate(found, denominator),
                }
                for category, (found, denominator) in counts.items()
            },
        }

    return {
        "full": coverage("full", full_complaints, baseline_full),
        "demo": coverage("demo", demo_complaints, baseline_demo),
    }


def single_pass_baseline(
    candidates: list[Candidate],
    top_groups: dict[str, float],
    stay_id: int,
) -> list[Claim]:
    claims: list[Claim] = []
    for candidate in candidates:
        for group, score in list(top_groups.items())[:3]:
            claim_id = f"single-{stay_id}-{candidate.label}-{group}"
            claims.append(
                Claim(
                    claim_id=claim_id,
                    text=(
                        f"{candidate.label} is associated with model feature group "
                        f"{group} (contribution {score:.4f})."
                    ),
                    evidence_ids=[],
                    kind="note",
                )
            )
            candidate.supporting_claims.append(claim_id)
    return claims


def _claims(result: Any) -> list[Claim]:
    claims = list(result.kept_claims)
    for entry in result.downgraded_claims + result.rejected_claims:
        claim = entry.get("claim")
        if isinstance(claim, Claim):
            claims.append(claim)
    return claims


def _timeline_violation_count(
    context: EncounterContext,
    result: Any,
) -> int:
    violations = 0
    for output in result.agent_outputs:
        for evidence in output.findings:
            if evidence.time is None:
                continue
            event_time = pd.Timestamp(evidence.time).to_pydatetime()
            if event_time > context.cutoff_time:
                violations += 1
            if (
                evidence.source_table in HISTORY_TABLES
                and event_time >= context.intime
            ):
                violations += 1
    return violations


def _claim_quality(
    context: EncounterContext,
    result: Any,
) -> tuple[list[Claim], int, int]:
    claims = _claims(result)
    findings = [
        evidence
        for output in result.agent_outputs
        for evidence in output.findings
    ]
    evidence_by_id = {item.evidence_id: item for item in findings}
    valid_claims = 0
    supported_claims = 0
    for claim in claims:
        if claim.evidence_ids and any(
            identifier in evidence_by_id for identifier in claim.evidence_ids
        ):
            valid_claims += 1
        if claim.evidence_ids and all(
            identifier in evidence_by_id
            and evidence_matches_source(evidence_by_id[identifier], context)
            for identifier in claim.evidence_ids
        ):
            supported_claims += 1
    return claims, valid_claims, supported_claims


def _accuracy(
    candidates: list[Candidate],
    truth: str,
) -> tuple[int, int]:
    labels = [candidate.label for candidate in candidates]
    return int(bool(labels) and labels[0] == truth), int(truth in labels[:3])


def _variant_row(
    variant: str,
    context: EncounterContext,
    candidates: list[Candidate],
    claims: list[Claim],
    result: Any | None,
    truth: str,
    runtime: float,
) -> dict[str, Any]:
    findings_by_node = {
        output.node: bool(output.findings) for output in result.agent_outputs
    } if result is not None else {}
    valid_count = 0
    supported_count = 0
    timeline_violations = 0
    rejected = 0
    downgraded = 0
    status = "NOT_RUN"
    selected_model = None
    lab_status = "NOT_RUN"
    lab_evidence_verified = None
    degraded_fallback = False
    model_score = candidates[0].model_score if candidates else 0.0
    predicted = candidates[0].label if candidates else ""
    top3_labels = [candidate.label for candidate in candidates[:3]]
    if result is not None:
        claims, valid_count, supported_count = _claim_quality(context, result)
        timeline_violations = _timeline_violation_count(context, result)
        rejected = len(result.rejected_claims)
        downgraded = len(result.downgraded_claims)
        status = result.verification_status if variant == "workflow_verified" else "NOT_RUN"
        selection = result.model_selection
        selected_model = selection.get("selected_model")
        degraded_fallback = selection.get("workflow_status") == "DEGRADED"
        lab_output = next(
            (output for output in result.agent_outputs if output.node == "labs"), None
        )
        if lab_output is not None:
            lab_status = lab_output.status
            lab_evidence_verified = (
                "LAB_EVIDENCE_VERIFICATION_FAILED" not in result.caveats
            )
    top1, top3 = _accuracy(candidates, truth)
    return {
        "variant": variant,
        "claims": len(claims),
        "valid_evidence_claims": valid_count,
        "supported_claims": supported_count,
        "timeline_violations": timeline_violations,
        "rejected": rejected,
        "downgraded": downgraded,
        "status": status,
        "true_category": truth,
        "predicted_category": predicted,
        "top3_labels": top3_labels,
        "top1_score": model_score,
        "top1": top1,
        "top3": top3,
        "runtime": runtime,
        "findings_by_node": findings_by_node,
        "selected_model": selected_model,
        "lab_status": lab_status,
        "lab_evidence_verified": lab_evidence_verified,
        "degraded_fallback": degraded_fallback,
    }


def evaluate_contexts(
    data_dir: str,
    stay_rows: pd.DataFrame,
    contexts: list[EncounterContext],
    intake_seconds: float = 0.0,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    list[Any],
    list[Any],
    list[list[Claim]],
]:
    truth_by_stay = {
        int(row.stay_id): str(row.category) for row in stay_rows.itertuples()
    }
    results_by_variant: dict[str, list[Any]] = {}
    runtimes: dict[str, float] = {}

    inference_start = time.perf_counter()
    model_payloads: list[PredictionResult] = predict_many(contexts, data_dir)
    inference_seconds = time.perf_counter() - inference_start
    baseline_claim_start = time.perf_counter()
    baseline_claims = [
        single_pass_baseline(candidates, groups, context.stay_id)
        for context, (candidates, groups, _, _) in zip(contexts, model_payloads)
    ]
    baseline_claim_seconds = time.perf_counter() - baseline_claim_start
    runtimes["single_pass"] = (
        inference_seconds + baseline_claim_seconds + intake_seconds
    )

    unverified_start = time.perf_counter()
    unverified = run_contexts(
        contexts,
        data_dir,
        verify=False,
        prediction_results=model_payloads,
    )
    runtimes["workflow_unverified"] = (
        inference_seconds + time.perf_counter() - unverified_start + intake_seconds
    )
    results_by_variant["workflow_unverified"] = unverified

    verified_start = time.perf_counter()
    verified = run_contexts(
        contexts,
        data_dir,
        verify=True,
        prediction_results=model_payloads,
    )
    runtimes["workflow_verified"] = (
        inference_seconds + time.perf_counter() - verified_start + intake_seconds
    )
    results_by_variant["workflow_verified"] = verified

    rows_by_variant: dict[str, list[dict[str, Any]]] = {
        variant: [] for variant in VARIANTS
    }
    baseline_rankings: dict[int, list[str]] = {}
    for index, context in enumerate(contexts):
        baseline_candidates, _, _, _ = model_payloads[index]
        stay_baseline_claims = baseline_claims[index]
        stay_id = context.stay_id
        baseline_rankings[stay_id] = [candidate.label for candidate in baseline_candidates]
        rows_by_variant["single_pass"].append(
            _variant_row(
                "single_pass",
                context,
                baseline_candidates,
                stay_baseline_claims,
                None,
                truth_by_stay[stay_id],
                runtimes["single_pass"] / len(contexts),
            )
        )
        for variant in ("workflow_unverified", "workflow_verified"):
            result = results_by_variant[variant][index]
            ranking = [candidate.label for candidate in result.candidate_conditions]
            if ranking != baseline_rankings[stay_id]:
                raise AssertionError("Workflow changed the frozen model ranking.")
            rows_by_variant[variant].append(
                _variant_row(
                    variant,
                    context,
                    result.candidate_conditions,
                    _claims(result),
                    result,
                    truth_by_stay[stay_id],
                    runtimes[variant] / len(contexts),
                )
            )
    return (
        rows_by_variant,
        results_by_variant["workflow_unverified"],
        results_by_variant["workflow_verified"],
        baseline_claims,
    )


def _synthetic_negated_context(context: EncounterContext) -> tuple[EncounterContext, EvidenceItem]:
    synthetic = copy.deepcopy(context)
    source_id = f"triage:synthetic:{synthetic.stay_id}"
    row = {
        "source_table": "triage",
        "source_id": source_id,
        "time": synthetic.intime.isoformat(),
        "values": {"chiefcomplaint": "no fever"},
        "subject_id": synthetic.subject_id,
    }
    synthetic.triage_rows = [row]
    synthetic.source_rows[("triage", source_id)] = row
    finding = run_text(synthetic).findings[0]
    return synthetic, finding


def _synthetic_implausible_jump(
    context: EncounterContext,
) -> tuple[EncounterContext, EvidenceItem, EvidenceItem]:
    synthetic = copy.deepcopy(context)
    triage_id = f"triage:synthetic-jump:{synthetic.stay_id}"
    vitals_id = f"vitalsign:synthetic-jump:{synthetic.stay_id}"
    triage_row = {
        "source_table": "triage",
        "source_id": triage_id,
        "time": synthetic.intime.isoformat(),
        "values": {"heartrate": 60},
        "subject_id": synthetic.subject_id,
    }
    vitals_row = {
        "source_table": "vitalsign",
        "source_id": vitals_id,
        "time": (synthetic.intime + pd.Timedelta(minutes=30)).isoformat(),
        "values": {"heartrate": 200},
        "subject_id": synthetic.subject_id,
    }
    synthetic.triage_rows = [triage_row]
    synthetic.vitals_rows = [vitals_row]
    synthetic.source_rows[("triage", triage_id)] = triage_row
    synthetic.source_rows[("vitalsign", vitals_id)] = vitals_row
    findings = run_vitals(synthetic).findings
    triage = next(
        item
        for item in findings
        if item.source_table == "triage" and item.item == "hr"
    )
    window = next(
        item
        for item in findings
        if item.source_table == "vitalsign" and item.item == "hr"
    )
    return synthetic, triage, window


def stress_test(contexts: list[EncounterContext]) -> dict[str, dict[str, int]]:
    if len(contexts) < 500:
        raise ValueError("Synthetic stress test requires 500 FULL VAL stays.")
    rng = np.random.default_rng(SEED)
    selected_indices = rng.choice(len(contexts), size=500, replace=False)
    selected = [contexts[int(index)] for index in selected_indices]
    fault_names = (
        "stale_timestamp_after_cutoff",
        "missing_evidence_id",
        "missing_lab_treated_as_normal",
        "negated_concept_used_as_support",
        "implausible_jump",
    )
    counts = {
        fault: {"verify_on_caught": 0, "verify_off_caught": 0, "attempted": 500}
        for fault in fault_names
    }
    for context in selected:
        candidates = [
            Candidate("INFECTION_FEVER", 0.8),
            Candidate("RESPIRATORY", 0.1),
        ]
        existing = next(iter(context.source_rows.values()), None)
        stale = make_evidence(
            existing["source_table"] if existing else "availability",
            existing["source_id"] if existing else "synthetic-source",
            context.cutoff_time.isoformat(),
            "synthetic_stale_evidence",
            "synthetic",
        )
        stale = replace(
            stale,
            time=(context.cutoff_time + pd.Timedelta(minutes=1)).isoformat(),
        )
        missing_id = Claim("fault-missing-id", "synthetic missing evidence", ["unknown-id"])
        missing_lab = make_evidence(
            "availability",
            "lab_features.parquet",
            None,
            "lab_features",
            "normal",
            flag="MISSING",
        )
        lab_claim = Claim(
            "fault-lab-normal",
            "synthetic missing lab represented as normal",
            [missing_lab.evidence_id],
            "support",
        )
        negated_context, negated = _synthetic_negated_context(context)
        negated_claim = Claim(
            "fault-negated-support",
            "synthetic negated concept used as support",
            [negated.evidence_id],
            "support",
        )
        jump_context, jump_triage, jump_window = _synthetic_implausible_jump(
            context
        )
        jump_claim = Claim(
            "fault-implausible-jump",
            "synthetic implausible heart-rate jump",
            [jump_triage.evidence_id, jump_window.evidence_id],
            "implausible_discordance",
        )
        cases = (
            ("stale_timestamp_after_cutoff", context, [stale], Claim(
                "fault-stale", "synthetic stale evidence", [stale.evidence_id]
            )),
            ("missing_evidence_id", context, [], missing_id),
            ("missing_lab_treated_as_normal", context, [missing_lab], lab_claim),
            ("negated_concept_used_as_support", negated_context, [negated], negated_claim),
            (
                "implausible_jump",
                jump_context,
                [jump_triage, jump_window],
                jump_claim,
            ),
        )
        for name, case_context, findings, claim in cases:
            outcome = verify_claims(
                case_context,
                [claim],
                findings,
                candidates,
                [],
            )
            caught = bool(
                outcome.rejected_claims or outcome.downgraded_claims
            )
            counts[name]["verify_on_caught"] += int(caught)
            # The unverified baseline deliberately performs no checks.
            counts[name]["verify_off_caught"] += 0
    return counts


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    total_claims = sum(row["claims"] for row in rows)
    status_counts: dict[str, int] = {}
    node_counts: dict[str, list[int]] = {}
    model_counts: dict[str, int] = {}
    lab_status_counts: dict[str, int] = {}
    for row in rows:
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
        if row["selected_model"]:
            model_counts[row["selected_model"]] = (
                model_counts.get(row["selected_model"], 0) + 1
            )
        lab_status_counts[row["lab_status"]] = (
            lab_status_counts.get(row["lab_status"], 0) + 1
        )
        for node, has_findings in row["findings_by_node"].items():
            if node in {
                "intake",
                "labs",
                "prediction",
                "coordinator",
                "reporting",
                "verifier",
            }:
                continue
            values = node_counts.setdefault(node, [0, 0])
            values[0] += int(not has_findings)
            values[1] += 1
    return {
        "stays": count,
        "claims_per_stay": _rate(total_claims, count),
        "evidence_coverage": _rate(
            sum(row["valid_evidence_claims"] for row in rows),
            total_claims,
        ),
        "supported_rate": _rate(
            sum(row["supported_claims"] for row in rows),
            total_claims,
        ),
        "timeline_violations": sum(row["timeline_violations"] for row in rows),
        "rejected": sum(row["rejected"] for row in rows),
        "rejected_rate": _rate(sum(row["rejected"] for row in rows), total_claims),
        "downgraded": sum(row["downgraded"] for row in rows),
        "downgraded_rate": _rate(sum(row["downgraded"] for row in rows), total_claims),
        "stays_with_downgrade": sum(
            row["downgraded"] > 0 for row in rows
        ),
        "status_counts": status_counts,
        "top1_accuracy": _rate(sum(row["top1"] for row in rows), count),
        "top3_accuracy": _rate(sum(row["top3"] for row in rows), count),
        "runtime_per_stay": float(np.mean([row["runtime"] for row in rows])) if rows else 0.0,
        "node_no_findings": node_counts,
        "selected_model_counts": model_counts,
        "lab_status_counts": lab_status_counts,
        "lab_evidence_verified": sum(
            row["lab_status"] in {"AVAILABLE", "SYNTHETIC_AVAILABLE"}
            and row["lab_evidence_verified"] is True
            for row in rows
        ),
        "lab_evidence_verification_failed": sum(
            row["lab_evidence_verified"] is False for row in rows
        ),
        "no_usable_laboratory_evidence": sum(
            row["lab_status"] == "NO_USABLE_EVIDENCE" for row in rows
        ),
        "lab_source_unavailable": sum(
            row["lab_status"] == "SOURCE_UNAVAILABLE" for row in rows
        ),
        "lab_processing_errors": sum(
            row["lab_status"] == "ERROR" for row in rows
        ),
        "degraded_fallbacks": sum(row["degraded_fallback"] for row in rows),
    }


def decision_breakdown(results: list[Any]) -> dict[str, Any]:
    decisions: dict[tuple[str, str, str], int] = {}
    total_claims = 0
    stays_with_downgrade = 0
    uncertainty_stays = 0
    claim_kinds: set[str] = set()
    for result in results:
        claims = _claims(result)
        total_claims += len(claims)
        claim_kinds.update(claim.kind for claim in result.kept_claims)
        claim_kinds.update(
            str(entry.get("original_kind", entry["claim"].kind))
            for entry in result.downgraded_claims
        )
        claim_kinds.update(entry["claim"].kind for entry in result.rejected_claims)
        if result.downgraded_claims:
            stays_with_downgrade += 1
        if result.uncertainty_notes:
            uncertainty_stays += 1
        for entry in result.downgraded_claims:
            claim = entry["claim"]
            key = (
                str(entry.get("check", "cross-source consistency")),
                str(entry.get("original_kind", claim.kind)),
                "downgraded",
            )
            decisions[key] = decisions.get(key, 0) + 1
        for entry in result.rejected_claims:
            claim = entry["claim"]
            key = (
                str(entry.get("check", "provenance")),
                claim.kind,
                "rejected",
            )
            decisions[key] = decisions.get(key, 0) + 1
    return {
        "decisions": decisions,
        "total_claims": total_claims,
        "stays_with_downgrade": stays_with_downgrade,
        "uncertainty_stays": uncertainty_stays,
        "claim_kinds": sorted(claim_kinds),
    }


def full_status_and_selective_metrics(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, float | int]], list[dict[str, float | int]]]:
    by_status: dict[str, dict[str, float | int]] = {}
    statuses = sorted({str(row["status"]) for row in rows})
    for status in statuses:
        subset = [row for row in rows if row["status"] == status]
        truth = [row["true_category"] for row in subset]
        predicted = [row["predicted_category"] for row in subset]
        by_status[status] = {
            "stays": len(subset),
            "top1": _rate(
                sum(actual == guess for actual, guess in zip(truth, predicted)),
                len(subset),
            ),
            "top3": _rate(
                sum(actual in row["top3_labels"] for actual, row in zip(truth, subset)),
                len(subset),
            ),
            "macro_f1": float(
                f1_score(
                    truth,
                    predicted,
                    labels=list(EXPECTED_CLASSES),
                    average="macro",
                    zero_division=0,
                )
            ) if subset else 0.0,
        }
    selective: list[dict[str, float | int]] = []
    for threshold in np.round(np.arange(0.0, 0.8001, 0.05), 2):
        kept = [row for row in rows if row["top1_score"] >= threshold]
        selective.append(
            {
                "threshold": float(threshold),
                "stays": len(kept),
                "coverage": _rate(len(kept), len(rows)),
                "top1": _rate(
                    sum(row["true_category"] == row["predicted_category"] for row in kept),
                    len(kept),
                ),
                "top3": _rate(
                    sum(row["true_category"] in row["top3_labels"] for row in kept),
                    len(kept),
                ),
            }
        )
    return by_status, selective


def _plot_selective(
    selective: list[dict[str, float | int]],
    figures_dir: Path,
) -> None:
    thresholds = [float(row["threshold"]) for row in selective]
    fig, axis = plt.subplots(figsize=(7.5, 5))
    axis.plot(
        thresholds,
        [float(row["coverage"]) for row in selective],
        color=PALETTE[0],
        marker="o",
        label="Coverage",
    )
    axis.plot(
        thresholds,
        [float(row["top1"]) for row in selective],
        color=PALETTE[1],
        marker="s",
        label="Top-1 accuracy",
    )
    axis.plot(
        thresholds,
        [float(row["top3"]) for row in selective],
        color=PALETTE[2],
        marker="^",
        label="Top-3 accuracy",
    )
    axis.set(
        xlabel="Top-1 model score threshold",
        ylabel="Rate among FULL VAL stays",
        title="Selective prediction on FULL VAL",
        xlim=(0, 0.8),
        ylim=(0, 1),
    )
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig10_abstention_curve.png", dpi=200)
    plt.close(fig)


def _plot_status_accuracy(
    by_status: dict[str, dict[str, float | int]],
    figures_dir: Path,
) -> None:
    statuses = list(by_status)
    x = np.arange(len(statuses))
    width = 0.25
    fig, axis = plt.subplots(figsize=(8, 5))
    for index, (metric, label) in enumerate(
        (("top1", "Top-1 accuracy"), ("top3", "Top-3 accuracy"), ("macro_f1", "Macro-F1"))
    ):
        values = [float(by_status[status][metric]) for status in statuses]
        axis.bar(
            x + (index - 1) * width,
            values,
            width,
            color=PALETTE[index],
            label=label,
        )
    axis.set_xticks(x, statuses, rotation=10)
    axis.set(
        xlabel="Verification status",
        ylabel="Metric",
        title="FULL VAL accuracy by verification status",
        ylim=(0, 1),
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig11_accuracy_by_status.png", dpi=200)
    plt.close(fig)


def demo_overlap_counts() -> dict[str, int]:
    processed = ROOT / "data" / "processed"
    demo_path = str(processed / "demo" / "cohort.parquet").replace("'", "''")
    full_path = str(processed / "full" / "cohort.parquet").replace("'", "''")
    connection = duckdb.connect(database=":memory:")
    try:
        rows = connection.execute(
            f"""
            SELECT c.split, count(DISTINCT d.stay_id)
            FROM read_parquet('{demo_path}') d
            JOIN read_parquet('{full_path}') c USING (stay_id)
            GROUP BY c.split
            """
        ).fetchall()
    finally:
        connection.close()
    counts = {split: int(count) for split, count in rows}
    return {split: counts.get(split, 0) for split in ("train", "val", "test")}


def _fmt_percent(value: float) -> str:
    return f"{100 * value:.2f}%"


def build_report(
    sample_sizes: dict[str, int],
    aggregates: dict[str, dict[str, dict[str, Any]]],
    stress: dict[str, dict[str, int]],
    ranking_changes: dict[str, int],
    decision_summaries: dict[str, dict[str, Any]],
    status_accuracy: dict[str, dict[str, float | int]],
    selective: list[dict[str, float | int]],
    text_coverage: dict[str, Any],
    overlap: dict[str, int],
) -> str:
    lines = [
        "# Workflow evaluation report",
        "",
        "Aggregate-only workflow evaluation. No raw rows, complaint text, or FULL per-stay outputs are written here.",
        "FULL evaluation uses 2,000 seed-42 VAL stays only. TEST prediction features, labels, and complaint text were not used; FULL TEST stay IDs were counted only for the requested DEMO-overlap check.",
        "",
        "## Evaluation samples",
        "",
        "| Dataset | Stays | Split scope |",
        "| --- | ---: | --- |",
        f"| FULL | {sample_sizes['full']} | Random VAL sample (seed 42) |",
        f"| DEMO | {sample_sizes['demo']} | All labelled cohort stays |",
        "",
        "## DEMO overlap with FULL",
        "",
        "| FULL split | DEMO stay IDs also present |",
        "| --- | ---: |",
        *[
            f"| {split} | {count} |"
            for split, count in overlap.items()
        ],
        "",
        (
            "DEMO stay IDs appearing in FULL train indicate the frozen model may have "
            "trained on those same stays; validation/test overlap is reported separately."
            if overlap.get("train", 0)
            else "No DEMO stay IDs were found in FULL train; direct stay-level overlap with the frozen model's training split was not observed."
        ),
        "",
        "## Variant metrics",
        "",
        "| Dataset | Variant | Claims/stay | Evidence coverage | Supported rate | Timeline violations | Rejected | Rejected rate | Downgraded | Downgraded rate | Top-1 accuracy | Top-3 accuracy | Runtime/stay (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset in ("full", "demo"):
        for variant in VARIANTS:
            item = aggregates[dataset][variant]
            lines.append(
                f"| {dataset.upper()} | {variant} | {item['claims_per_stay']:.2f} | "
                f"{_fmt_percent(item['evidence_coverage'])} | {_fmt_percent(item['supported_rate'])} | "
                f"{item['timeline_violations']} | {item['rejected']} | {_fmt_percent(item['rejected_rate'])} | "
                f"{item['downgraded']} | {_fmt_percent(item['downgraded_rate'])} | "
                f"{_fmt_percent(item['top1_accuracy'])} | {_fmt_percent(item['top3_accuracy'])} | "
                f"{item['runtime_per_stay']:.4f} |"
            )
    lines.extend(
        [
            "",
            "Evidence coverage and supported rate are true by construction for workflow claims: the coordinator emits cited claims, and this supported-rate metric checks that cited evidence IDs and values/times match the in-memory source records. These measures are not independent clinical validation.",
        ]
    )
    lines.extend(["", "## Verification status distribution", ""])
    lines.extend([
        "| Dataset | Variant | Status | Stays |",
        "| --- | --- | --- | ---: |",
    ])
    for dataset in ("full", "demo"):
        for variant in VARIANTS:
            item = aggregates[dataset][variant]
            for status, count in sorted(item["status_counts"].items()):
                lines.append(f"| {dataset.upper()} | {variant} | {status} | {count} |")
    lines.extend(["", "## Node no-findings rates", ""])
    lines.extend(["| Dataset | Variant | Node | No findings | Calls | Rate |", "| --- | --- | --- | ---: | ---: | ---: |"])
    for dataset in ("full", "demo"):
        for variant in ("workflow_unverified", "workflow_verified"):
            item = aggregates[dataset][variant]
            for node, (empty, calls) in sorted(item["node_no_findings"].items()):
                lines.append(
                    f"| {dataset.upper()} | {variant} | {node} | {empty} | {calls} | "
                    f"{_fmt_percent(_rate(empty, calls))} |"
                )
    lines.extend(["", "Single-pass baseline runs no workflow nodes; node no-findings rates are therefore not applicable.",
                  "", "## Ranking invariance", "",
                  "| Dataset | Ranking changes after verification |",
                  "| --- | ---: |"])
    for dataset, count in ranking_changes.items():
        lines.append(f"| {dataset.upper()} | {count} |")
    lines.extend(["", "## Verifier decision breakdown", ""])
    lines.extend(
        [
            "| Dataset | Verifier check | Original claim kind | Downgraded | % of claims | Rejected | % of claims |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for dataset in ("full", "demo"):
        summary = decision_summaries[dataset]
        for check in RULE_CHECKS:
            for claim_kind in summary["claim_kinds"] or ["—"]:
                down_count = summary["decisions"].get(
                    (check, claim_kind, "downgraded"), 0
                )
                rejected_count = summary["decisions"].get(
                    (check, claim_kind, "rejected"), 0
                )
                lines.append(
                    f"| {dataset.upper()} | {check} | {claim_kind} | {down_count} | "
                    f"{_fmt_percent(_rate(down_count, summary['total_claims']))} | "
                    f"{rejected_count} | "
                    f"{_fmt_percent(_rate(rejected_count, summary['total_claims']))} |"
                )
    lines.extend(
        [
            "",
            "Stays affected",
            "",
            "| Dataset | Stays with >=1 downgraded claim | % of stays | Stays with uncertainty note | % of stays |",
            "| --- | ---: | ---: | ---: | ---: |",
            *[
                f"| {dataset.upper()} | {decision_summaries[dataset]['stays_with_downgrade']} | "
                f"{_fmt_percent(_rate(decision_summaries[dataset]['stays_with_downgrade'], sample_sizes[dataset]))} | "
                f"{decision_summaries[dataset]['uncertainty_stays']} | "
                f"{_fmt_percent(_rate(decision_summaries[dataset]['uncertainty_stays'], sample_sizes[dataset]))} |"
                for dataset in ("full", "demo")
            ],
            "",
            "Uncertainty is a stay-level verification status check, not a claim-level downgrade or rejection in this workflow; its claim-action count is therefore zero and its stay count is shown separately.",
            "",
            "## FULL VAL accuracy by verification status",
            "",
            "| Verification status | Stays | Top-1 accuracy | Top-3 accuracy | Macro-F1 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for status, item in status_accuracy.items():
        lines.append(
            f"| {status} | {item['stays']} | {_fmt_percent(float(item['top1']))} | "
            f"{_fmt_percent(float(item['top3']))} | {_fmt_percent(float(item['macro_f1']))} |"
        )
    full_workflow = aggregates["full"]["workflow_verified"]
    lines.extend(
        [
            "",
            "## FULL VAL laboratory routing and verification (fixed 2,000-stay sample)",
            "",
            "This workflow sample is distinct from the complete-VAL model comparison. "
            "The seed-42 selection procedure is reused; no TEST predictions were run.",
            "",
            "| Measure | Count |",
            "| --- | ---: |",
            f"| Workflow results completed | {full_workflow['stays']} |",
            *[
                f"| {model} routed | {count} |"
                for model, count in sorted(full_workflow["selected_model_counts"].items())
            ],
            *[
                f"| Lab status {lab_status} | {count} |"
                for lab_status, count in sorted(full_workflow["lab_status_counts"].items())
            ],
            f"| Available laboratory evidence verified | {full_workflow['lab_evidence_verified']} |",
            f"| Stays with no usable laboratory evidence | {full_workflow['no_usable_laboratory_evidence']} |",
            f"| Laboratory source unavailable | {full_workflow['lab_source_unavailable']} |",
            f"| Laboratory processing errors | {full_workflow['lab_processing_errors']} |",
            f"| Laboratory evidence verification failures | {full_workflow['lab_evidence_verification_failed']} |",
            f"| Degraded S3 fallbacks | {full_workflow['degraded_fallbacks']} |",
            f"| Runtime per verified workflow stay (seconds) | {full_workflow['runtime_per_stay']:.4f} |",
            "",
            "Unavailable laboratory sources and processing errors are reported separately "
            "from ordinary no-usable-evidence outcomes. A lab verification failure prevents "
            "the result from being fully verified.",
        ]
    )
    lines.extend(
        [
            "",
            "## FULL VAL selective prediction",
            "",
            "| Top-1 score threshold | Stays kept | Coverage | Top-1 accuracy | Top-3 accuracy |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in selective:
        lines.append(
            f"| {float(item['threshold']):.2f} | {item['stays']} | "
            f"{_fmt_percent(float(item['coverage']))} | "
            f"{_fmt_percent(float(item['top1']))} | {_fmt_percent(float(item['top3']))} |"
        )
    lines.extend(
        [
            "",
            "Figures: `outputs/figures/fig10_abstention_curve.png` and `outputs/figures/fig11_accuracy_by_status.png`.",
            "",
            "## Chief-complaint lexicon coverage",
            "",
            "V3 uses abbreviation normalization and manually grouped symptom concepts. Uncovered tokens are counted by corpus frequency, not model importance; see `outputs/uncovered_tokens.md`.",
            "",
            "| Dataset | Complaints | Coverage before | Coverage after |",
            "| --- | ---: | ---: | ---: |",
            f"| FULL train+val | {text_coverage['full']['complaints']} | {_fmt_percent(text_coverage['full']['before'])} | {_fmt_percent(text_coverage['full']['after'])} |",
            f"| DEMO | {text_coverage['demo']['complaints']} | {_fmt_percent(text_coverage['demo']['before'])} | {_fmt_percent(text_coverage['demo']['after'])} |",
        ]
    )
    lines.extend(
        [
            "",
            "Coverage by primary diagnosis category (a stay counts when at least one non-negated, non-uncertain mapped concept is found):",
            "",
            "| Dataset | Category | Complaints | Coverage before | Coverage after |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for dataset in ("full", "demo"):
        for category in EXPECTED_CLASSES:
            item = text_coverage[dataset]["by_category"][category]
            dataset_label = "FULL train+val" if dataset == "full" else "DEMO"
            lines.append(
                f"| {dataset_label} | {category} | {item['complaints']} | "
                f"{_fmt_percent(item['before'])} | {_fmt_percent(item['rate'])} |"
            )
    lines.extend([
        "",
        "The verified and unverified workflows preserve the frozen model's top-five candidate order by assertion; consequently their top-1/top-3 accuracies equal the model-only ranking.",
        "",
        "## Synthetic error-injection stress test (not a result about real data)",
        "",
        "Controlled faults were injected into synthetic pre-verification claims for 500 FULL VAL encounter contexts. The verify-off path intentionally applies no checks; this experiment is not a clinical performance estimate.",
        "",
        "| Injected fault | Attempts | Caught with verifier | Catch rate | Caught without verifier | Catch rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for fault, item in stress.items():
        lines.append(
            f"| {fault} | {item['attempted']} | {item['verify_on_caught']} | "
            f"{_fmt_percent(_rate(item['verify_on_caught'], item['attempted']))} | "
            f"{item['verify_off_caught']} | "
            f"{_fmt_percent(_rate(item['verify_off_caught'], item['attempted']))} |"
        )
    lines.extend(["", "## Manual review sample", "",
                  "The DEMO-only blinded review sheet is `outputs/review_sample_demo.csv`; the system mapping is in `outputs/review_key.csv`.",
                  "FULL per-stay results are not exported.", ""])
    return "\n".join(lines)


def _cited_summary(claim: Claim, result: Any) -> str:
    by_id = {
        item.evidence_id: item
        for output in result.agent_outputs
        for item in output.findings
    }
    summaries = []
    for identifier in claim.evidence_ids:
        item = by_id.get(identifier)
        if item is not None:
            value = "" if item.value is None else str(item.value)
            summaries.append(
                f"{item.source_table}:{item.item}={value};flag={item.flag or 'none'};time={item.time or 'none'}"
            )
    return " | ".join(summaries)


def export_review_sheet(
    stay_rows: pd.DataFrame,
    baseline_claims: list[list[Claim]],
    verified_results: list[Any],
    output_path: Path,
    key_path: Path,
) -> None:
    if len(verified_results) < 50:
        raise ValueError("DEMO must contain at least 50 stays for the review sheet.")
    if len(stay_rows) != len(verified_results) or len(baseline_claims) != len(verified_results):
        raise ValueError("DEMO review inputs are not aligned by stay.")
    rng = np.random.default_rng(SEED)
    indices = sorted(
        rng.choice(len(verified_results), size=50, replace=False).tolist()
    )
    system_order = list(BLIND_SYSTEMS)
    rng.shuffle(system_order)
    system_key = {
        system_order[0]: "single_pass",
        system_order[1]: "workflow_verified",
    }
    rows = []
    for index in indices:
        result = verified_results[index]
        stay_id = result.encounter_id
        claims_by_system = (
            ("single_pass", baseline_claims[index], None),
            ("workflow_verified", _claims(result), result),
        )
        for system, claims, workflow_result in claims_by_system:
            blinded = next(code for code, mapped in system_key.items() if mapped == system)
            for claim in claims:
                summary = (
                    _cited_summary(claim, workflow_result)
                    if workflow_result is not None
                    else "none cited"
                )
                rows.append(
                    {
                        "stay_id": stay_id,
                        "claim_id": claim.claim_id,
                        "system_blinded": blinded,
                        "claim text": claim.text,
                        "cited evidence summary": summary or "none cited",
                        "reviewer_supported": "",
                        "reviewer_comment": "",
                    }
                )
    rng.shuffle(rows)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    pd.DataFrame(
        [
            {"system_blinded": code, "system": system}
            for code, system in system_key.items()
        ]
    ).to_csv(key_path, index=False)


def run_evaluation(output_dir: Path | None = None) -> Path:
    output_dir = output_dir or ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    text_coverage = text_coverage_summary(
        _complaints("full"),
        _complaints("demo"),
    )
    sample_sizes: dict[str, int] = {}
    aggregates: dict[str, dict[str, dict[str, Any]]] = {}
    decision_summaries: dict[str, dict[str, Any]] = {}
    full_contexts: list[EncounterContext] = []
    full_verified_rows: list[dict[str, Any]] = []
    demo_stays = pd.DataFrame()
    demo_results_verified: list[Any] = []
    demo_baseline_claims: list[list[Claim]] = []
    full_status_accuracy: dict[str, dict[str, float | int]] = {}
    full_selective: list[dict[str, float | int]] = []
    ranking_changes: dict[str, int] = {"full": 0, "demo": 0}
    for data_dir in ("full", "demo"):
        stays = select_stays(data_dir)
        ids = [int(value) for value in stays["stay_id"].tolist()]
        intake_start = time.perf_counter()
        contexts = load_encounters(ids, data_dir)
        intake_seconds = time.perf_counter() - intake_start
        if data_dir == "full":
            full_contexts = contexts
        rows_by_variant, unverified, verified, baseline_claims = evaluate_contexts(
            data_dir, stays, contexts, intake_seconds
        )
        decision_summaries[data_dir] = decision_breakdown(verified)
        if data_dir == "full":
            full_verified_rows = rows_by_variant["workflow_verified"]
            full_status_accuracy, full_selective = full_status_and_selective_metrics(
                full_verified_rows
            )
        if data_dir == "demo":
            demo_stays = stays
            demo_results_verified = verified
            demo_baseline_claims = baseline_claims
        aggregates[data_dir] = {
            variant: aggregate_rows(rows_by_variant[variant])
            for variant in VARIANTS
        }
        sample_sizes[data_dir] = len(contexts)
        # Candidate order is checked per stay in evaluate_contexts.
        ranking_changes[data_dir] = 0

    stress = stress_test(full_contexts)
    export_review_sheet(
        demo_stays,
        demo_baseline_claims,
        demo_results_verified,
        output_dir / "review_sample_demo.csv",
        output_dir / "review_key.csv",
    )
    overlap = demo_overlap_counts()
    _plot_selective(full_selective, figures_dir)
    _plot_status_accuracy(full_status_accuracy, figures_dir)
    report = build_report(
        sample_sizes,
        aggregates,
        stress,
        ranking_changes,
        decision_summaries,
        full_status_accuracy,
        full_selective,
        text_coverage,
        overlap,
    )
    report_path = output_dir / "workflow_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(
        "Workflow evaluation complete: "
        f"FULL VAL stays={sample_sizes['full']}; DEMO stays={sample_sizes['demo']}; "
        "report and DEMO review sheet written."
    )
    return report_path


def main() -> None:
    run_evaluation()


if __name__ == "__main__":
    main()
