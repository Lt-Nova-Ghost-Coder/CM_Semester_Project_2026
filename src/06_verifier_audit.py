"""Diagnostics-only audit of cross-source downgrades and uncertainty triggers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

_EVAL_SPEC = importlib.util.spec_from_file_location(
    "workflow_eval_for_verifier_audit", SRC / "04_workflow_eval.py"
)
if _EVAL_SPEC is None or _EVAL_SPEC.loader is None:
    raise ImportError("Cannot load the established workflow evaluation helpers.")
workflow_eval = importlib.util.module_from_spec(_EVAL_SPEC)
_EVAL_SPEC.loader.exec_module(workflow_eval)

from agents.intake import EncounterContext, load_encounters  # noqa: E402
from agents.prediction import PredictionResult, predict_many  # noqa: E402
from agents.schemas import Claim, EvidenceItem  # noqa: E402
from agents.workflow import run_contexts  # noqa: E402


SEED = 42
BOOTSTRAP_RESAMPLES = 200
AUDIT_KINDS = (
    "change_over_time",
    "implausible_discordance",
    "complaint_objective_mismatch",
    "not_comparable",
)
TRIGGER_ORDER = (
    "top-1 score < 0.35",
    "top-1 minus top-2 < 0.05",
    "no vitals in window",
    "labs unavailable",
    "no complaint concepts found",
)


def _result_evidence(result: Any) -> dict[str, EvidenceItem]:
    return {
        evidence.evidence_id: evidence
        for output in result.agent_outputs
        for evidence in output.findings
    }


def _finite_number(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if np.isfinite(numeric) else None


def conflict_details(
    context: EncounterContext,
    result: Any,
) -> list[dict[str, Any]]:
    del context
    evidence_by_id = _result_evidence(result)
    rows: list[dict[str, Any]] = []
    claims = list(result.kept_claims) + [
        entry["claim"] for entry in result.downgraded_claims
    ]
    for claim in claims:
        entry = next(
            (
                item
                for item in result.downgraded_claims
                if item["claim"].claim_id == claim.claim_id
            ),
            None,
        )
        kind = entry.get("original_kind", claim.kind) if entry else claim.kind
        if kind not in AUDIT_KINDS[:-1]:
            continue
        cited = [
            evidence_by_id[identifier]
            for identifier in claim.evidence_ids
            if identifier in evidence_by_id
        ]
        ordered = sorted(cited, key=lambda item: (item.time or "", item.source_id))
        first = ordered[0] if ordered else None
        second = ordered[1] if len(ordered) > 1 else None
        is_mismatch = kind == "complaint_objective_mismatch"
        vital = next((item.item for item in cited if item.item != "complaint_concept"), None)
        value_a = first.value if first is not None else None
        value_b = second.value if second is not None else None
        difference = None
        if (
            not is_mismatch
            and first is not None
            and second is not None
            and _finite_number(first.value) is not None
            and _finite_number(second.value) is not None
        ):
            difference = abs(
                float(first.value) - float(second.value)
            )
        rows.append(
            {
                "stay_id": int(result.encounter_id),
                "kind": kind,
                "type": "complaint_vs_temp" if is_mismatch else str(vital),
                "value_a": value_a,
                "unit_a": first.unit if first is not None else None,
                "time_a": first.time if first is not None else None,
                "value_b": value_b,
                "unit_b": second.unit if second is not None else None,
                "time_b": second.time if second is not None else None,
                "difference": difference,
                "claim_text": claim.text,
            }
        )
    coordinator = next(
        (output for output in result.agent_outputs if output.node == "coordinator"),
        None,
    )
    if coordinator is not None:
        for note in coordinator.notes:
            parts = note.split(":")
            if len(parts) != 3 or parts[0] != "not_comparable":
                continue
            item, count_text = parts[1:]
            try:
                count = int(count_text)
            except ValueError:
                continue
            triage = [
                evidence
                for evidence in evidence_by_id.values()
                if evidence.source_table == "triage" and evidence.item == item
            ]
            window = [
                evidence
                for evidence in evidence_by_id.values()
                if evidence.source_table == "vitalsign" and evidence.item == item
            ]
            triage_options = triage or [None]
            window_options = window or [None]
            skipped_pairs = [
                (left, right)
                for left in triage_options
                for right in window_options
                if (
                    left is None
                    or right is None
                    or left.flag in {None, "INVALID", "MISSING"}
                    or right.flag in {None, "INVALID", "MISSING"}
                    or _finite_number(left.value) is None
                    or _finite_number(right.value) is None
                    or left.unit != right.unit
                )
            ]
            left, right = max(
                skipped_pairs,
                key=lambda pair: (
                    pair[1].time if pair[1] is not None and pair[1].time else "",
                    pair[1].source_id if pair[1] is not None else "",
                ),
                default=(None, None),
            )
            rows.append(
                {
                    "stay_id": int(result.encounter_id),
                    "kind": "not_comparable",
                    "type": item,
                    "value_a": left.value if left else None,
                    "unit_a": left.unit if left else None,
                    "time_a": left.time if left else None,
                    "value_b": right.value if right else None,
                    "unit_b": right.unit if right else None,
                    "time_b": right.time if right else None,
                    "difference": None,
                    "event_count": count,
                    "claim_text": "At least one comparison was skipped because a value was missing or invalid.",
                }
            )
    return rows


def _iqr(values: list[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    return float(median), float(q25), float(q75)


def aggregate_conflicts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["kind"], row["type"]), []).append(row)
    total = sum(int(row.get("event_count", 1)) for row in rows)
    result = []
    for (kind, field), group in sorted(groups.items()):
        group_count = sum(int(row.get("event_count", 1)) for row in group)
        differences = [
            float(row["difference"])
            for row in group
            if row["difference"] is not None
        ]
        median, q25, q75 = _iqr(differences)
        result.append(
            {
                "kind": kind,
                "type": field,
                "count": group_count,
                "percent": group_count / total if total else 0.0,
                "difference_n": len(differences),
                "median": median,
                "q25": q25,
                "q75": q75,
            }
        )
    return result


def trigger_rows(
    contexts: list[EncounterContext],
    predictions: list[PredictionResult],
    results: list[Any],
    labels: dict[int, str],
) -> list[dict[str, Any]]:
    rows = []
    for context, prediction, result in zip(contexts, predictions, results):
        candidates = prediction[0]
        top_score = candidates[0].model_score if candidates else 0.0
        margin = (
            top_score - candidates[1].model_score
            if len(candidates) > 1
            else top_score
        )
        text_output = next(
            (output for output in result.agent_outputs if output.node == "text"),
            None,
        )
        has_concept = bool(text_output and text_output.findings)
        flags = {
            "top-1 score < 0.35": top_score < 0.35,
            "top-1 minus top-2 < 0.05": margin < 0.05,
            "no vitals in window": not bool(context.vitals_rows),
            "labs unavailable": any(
                output.node == "labs" and output.status == "NOT_AVAILABLE"
                for output in result.agent_outputs
            ),
            "no complaint concepts found": not has_concept,
        }
        rows.append(
            {
                "stay_id": context.stay_id,
                "subject_id": context.subject_id,
                "status": result.verification_status,
                "true_category": labels[context.stay_id],
                "top1": candidates[0].label if candidates else None,
                "top3": [candidate.label for candidate in candidates[:3]],
                "triggers": flags,
            }
        )
    return rows


def trigger_summary(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    trigger_metrics = []
    for trigger in TRIGGER_ORDER:
        subset = [row for row in rows if row["triggers"][trigger]]
        correct_top1 = sum(row["true_category"] == row["top1"] for row in subset)
        correct_top3 = sum(row["true_category"] in row["top3"] for row in subset)
        trigger_metrics.append(
            {
                "name": trigger,
                "count": len(subset),
                "percent": len(subset) / len(rows) if rows else 0.0,
                "top1": correct_top1 / len(subset) if subset else None,
                "top3": correct_top3 / len(subset) if subset else None,
            }
        )
    no_trigger = [
        row for row in rows if not any(row["triggers"].values())
    ]
    trigger_metrics.append(
        {
            "name": "no listed trigger",
            "count": len(no_trigger),
            "percent": len(no_trigger) / len(rows) if rows else 0.0,
            "top1": (
                sum(row["true_category"] == row["top1"] for row in no_trigger)
                / len(no_trigger)
                if no_trigger
                else None
            ),
            "top3": (
                sum(row["true_category"] in row["top3"] for row in no_trigger)
                / len(no_trigger)
                if no_trigger
                else None
            ),
        }
    )

    overlaps: dict[tuple[str, ...], int] = {}
    for row in rows:
        active = tuple(
            trigger
            for trigger in TRIGGER_ORDER
            if row["triggers"][trigger]
        )
        overlaps[active] = overlaps.get(active, 0) + 1
    overlap_rows = [
        {
            "triggers": active,
            "count": count,
            "percent": count / len(rows) if rows else 0.0,
        }
        for active, count in sorted(
            overlaps.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]
    return trigger_metrics, overlap_rows


def kind_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts = {kind: 0 for kind in AUDIT_KINDS}
    for row in rows:
        counts[row["kind"]] += int(row.get("event_count", 1))
    total = sum(counts.values())
    return [
        {
            "kind": kind,
            "count": count,
            "percent": count / total if total else 0.0,
        }
        for kind, count in counts.items()
    ]


def status_caveat_accuracy(
    contexts: list[EncounterContext],
    predictions: list[PredictionResult],
    results: list[Any],
    labels: dict[int, str],
) -> list[dict[str, Any]]:
    rows = []
    for context, prediction, result in zip(contexts, predictions, results):
        candidates = prediction[0]
        rows.append(
            {
                "status": result.verification_status,
                "caveats": set(result.caveats),
                "true": labels[context.stay_id],
                "top1": candidates[0].label if candidates else None,
                "top3": [candidate.label for candidate in candidates[:3]],
            }
        )
    groups = [
        ("LOW_CONFIDENCE", lambda row: row["status"] == "LOW_CONFIDENCE"),
        *(
            (code, lambda row, code=code: code in row["caveats"])
            for code in (
                "NO_VITALS_IN_WINDOW",
                "NO_LABS",
                "NO_COMPLAINT_CONCEPTS",
            )
        ),
        (
            "NO_CAVEAT_BESIDES_NO_LABS",
            lambda row: row["caveats"] == {"NO_LABS"},
        ),
    ]
    summary = []
    for name, predicate in groups:
        subset = [row for row in rows if predicate(row)]
        summary.append(
            {
                "group": name,
                "stays": len(subset),
                "top1": (
                    sum(row["true"] == row["top1"] for row in subset) / len(subset)
                    if subset
                    else None
                ),
                "top3": (
                    sum(row["true"] in row["top3"] for row in subset) / len(subset)
                    if subset
                    else None
                ),
            }
        )
    return summary


def clustered_status_accuracy_ci(
    rows: list[dict[str, Any]],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
) -> dict[str, float | int]:
    caveats = [
        row for row in rows if row["status"] == "VERIFIED_WITH_CAVEATS"
    ]
    insufficient = [
        row for row in rows if row["status"] == "LOW_CONFIDENCE"
    ]
    if not caveats or not insufficient:
        raise ValueError("Both caveat and low-confidence groups must be represented.")
    observed_caveats = np.mean(
        [row["true_category"] == row["top1"] for row in caveats]
    )
    observed_insufficient = np.mean(
        [row["true_category"] == row["top1"] for row in insufficient]
    )
    observed_difference = float(observed_caveats - observed_insufficient)

    by_subject: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_subject.setdefault(int(row["subject_id"]), []).append(row)
    subjects = list(by_subject)
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    attempts = 0
    while len(estimates) < resamples and attempts < resamples * 20:
        attempts += 1
        selected = rng.choice(len(subjects), size=len(subjects), replace=True)
        sample = [
            row
            for position in selected
            for row in by_subject[subjects[int(position)]]
        ]
        sample_caveats = [
            row for row in sample if row["status"] == "VERIFIED_WITH_CAVEATS"
        ]
        sample_insufficient = [
            row for row in sample if row["status"] == "LOW_CONFIDENCE"
        ]
        if not sample_caveats or not sample_insufficient:
            continue
        accuracy_caveats = np.mean(
            [row["true_category"] == row["top1"] for row in sample_caveats]
        )
        accuracy_insufficient = np.mean(
            [row["true_category"] == row["top1"] for row in sample_insufficient]
        )
        estimates.append(float(accuracy_caveats - accuracy_insufficient))
    if len(estimates) != resamples:
        raise RuntimeError("Could not obtain all clustered bootstrap replicates.")
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return {
        "resamples": resamples,
        "observed_difference": observed_difference,
        "ci_low": float(lower),
        "ci_high": float(upper),
        "caveats_accuracy": float(observed_caveats),
        "insufficient_accuracy": float(observed_insufficient),
    }


def _status_and_lab_summary(results: list[Any]) -> dict[str, Any]:
    status_counts: dict[str, int] = {}
    lab_caveat_count = 0
    lab_stub_status: dict[str, int] = {}
    for result in results:
        status_counts[result.verification_status] = (
            status_counts.get(result.verification_status, 0) + 1
        )
        lab_caveat = "NO_LABS" in result.caveats
        lab_caveat_count += int(lab_caveat)
        if lab_caveat:
            lab_stub_status[result.verification_status] = (
                lab_stub_status.get(result.verification_status, 0) + 1
            )
    return {
        "status_counts": status_counts,
        "lab_caveat_count": lab_caveat_count,
        "lab_stub_status": lab_stub_status,
    }


def _fmt_rate(value: float | None) -> str:
    return "N/A" if value is None else f"{100 * value:.2f}%"


def _fmt_number(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.3f}"


def build_report(
    full_details: list[dict[str, Any]],
    demo_details: list[dict[str, Any]],
    demo_examples: dict[str, list[dict[str, Any]]],
    full_accuracy: list[dict[str, Any]],
    demo_accuracy: list[dict[str, Any]],
    status_lab: dict[str, Any],
    bootstrap: dict[str, float | int],
    full_stay_count: int,
    demo_stay_count: int,
) -> str:
    full_kind_summary = kind_summary(full_details)
    demo_kind_summary = kind_summary(demo_details)
    lines = [
        "# Verifier diagnostics audit",
        "",
        "Diagnostics only; model scores and candidate ranking were not changed. FULL sections contain aggregates only. The 2,000 seed-42 FULL VAL stays and all DEMO stays were evaluated.",
        "",
        "## A. Exact cross-source consistency rule",
        "",
        "The coordinator compares cleaned triage values with in-window vitals for `temp_f`, `hr`, `rr`, `spo2`, and `sbp`. DBP is deliberately excluded because it has no screening abnormality flag. If either side is missing, invalid, non-finite, or has a different unit, that pair is skipped and counted as `not_comparable` for the field; it is not a conflict. The coordinator chooses the latest in-window pair whose valid screening flags differ, and cites those exact two evidence items.",
        "",
        "Screening flags: temperature HIGH >100.4 °F, LOW <96.8 °F; HR HIGH >100 bpm, LOW <50 bpm; RR HIGH >20/min; SpO2 LOW <92%; SBP LOW <90 or HIGH >180 mmHg. Cleaning accepts temperature 80-110 °F (raw values <45 are converted from Celsius), HR 20-250 bpm, RR 4-70/min, SpO2 50-100%, and SBP 40-300 mmHg. Other values are INVALID and skipped.",
        "",
        "A valid, NORMAL temperature paired with a PRESENT fever complaint creates `complaint_objective_mismatch`, a note-only claim; the latest normal temperature is cited with the fever concept. For flag-changing vital pairs, the per-30-minute rate limits are 3 °F, 60 bpm, 20 breaths/min, 15 SpO2 percentage points, and 60 mmHg SBP. Limits scale linearly by elapsed time, with a one-minute minimum interval. Within the limit the claim is `change_over_time` and is kept as a note: “may reflect clinical change or treatment; not an inconsistency”. Above the limit it is `implausible_discordance` and only this kind is downgraded.",
        "",
        "A `change_over_time` or mismatch is not an inconsistency and is kept. Negated concepts cannot support candidates. The verifier status is LOW_CONFIDENCE if top score <0.35 or top-two margin <0.05; otherwise, missing inputs are caveat codes NO_VITALS_IN_WINDOW, NO_LABS, and NO_COMPLAINT_CONCEPTS. With no caveats, status is VERIFIED. The unavailable labs stub contributes NO_LABS only and does not by itself force LOW_CONFIDENCE.",
        "",
        "## B. Event counts by kind",
        "",
        f"Denominators are counted comparison events (FULL n={full_stay_count} stays; DEMO n={demo_stay_count} stays). `not_comparable` counts skipped pairs, using the coordinator's per-field counter.",
        "",
        "| Dataset | Kind | Count | % of events |",
        "| --- | --- | ---: | ---: |",
    ]
    for dataset, summary in (
        ("FULL VAL", full_kind_summary),
        ("DEMO", demo_kind_summary),
    ):
        for row in summary:
            lines.append(
                f"| {dataset} | {row['kind']} | {row['count']} | "
                f"{_fmt_rate(row['percent'])} |"
            )
    lines.extend(
        [
            "",
            "Absolute cleaned-value differences (native units) for triage/window flag changes:",
            "",
            "| Dataset | Kind | Field | Pairs | Difference n | Median | IQR (Q1-Q3) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for dataset, details in (("FULL VAL", full_details), ("DEMO", demo_details)):
        for row in aggregate_conflicts(details):
            if row["kind"] not in {"change_over_time", "implausible_discordance"}:
                continue
            iqr = (
                f"{_fmt_number(row['q25'])}-{_fmt_number(row['q75'])}"
                if row["q25"] is not None
                else "N/A"
            )
            lines.append(
                f"| {dataset} | {row['kind']} | {row['type']} | {row['count']} | "
                f"{row['difference_n']} | {_fmt_number(row['median'])} | {iqr} |"
            )
    lines.extend(
        [
            "",
            "Skipped comparison counts by field:",
            "",
            "| Dataset | Field | Skipped pairs | % of dataset's not-comparable pairs |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for dataset, details in (("FULL VAL", full_details), ("DEMO", demo_details)):
        grouped = [
            row
            for row in aggregate_conflicts(details)
            if row["kind"] == "not_comparable"
        ]
        total = sum(row["count"] for row in grouped)
        for row in grouped:
            lines.append(
                f"| {dataset} | {row['type']} | {row['count']} | "
                f"{_fmt_rate(row['count'] / total if total else 0.0)} |"
            )
    lines.extend(
        [
            "",
            "## C. Verification-status and caveat-group accuracy",
            "",
            "Accuracy uses the unchanged model ranking. Caveat groups overlap; the final row contains stays whose only caveat is NO_LABS.",
            "",
            "| Dataset | Group | Stays | Top-1 accuracy | Top-3 accuracy |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for dataset, summary in (
        ("FULL VAL", full_accuracy),
        ("DEMO", demo_accuracy),
    ):
        for row in summary:
            lines.append(
                f"| {dataset} | {row['group']} | {row['stays']} | "
                f"{_fmt_rate(row['top1'])} | {_fmt_rate(row['top3'])} |"
            )
    lines.extend(
        [
            "",
            "## D. DEMO examples by event kind",
            "",
            "Up to 30 seeded unique DEMO examples per kind are shown; when the DEMO run produced fewer than 30 events of a kind, all available examples are shown. Values and times are cited evidence values; missing/invalid values appear as `None`. FULL per-stay data is not displayed.",
        ]
    )
    for kind in AUDIT_KINDS:
        lines.append(
            f"\n### {kind} ({len(demo_examples[kind])} examples)\n\n"
            "| stay_id | field/type | value A | unit A | time A | value B | unit B | time B | claim/note |\n"
            "| ---: | --- | --- | --- | --- | --- | --- | --- | --- |"
        )
        for row in demo_examples[kind]:
            lines.append(
                f"| {row['stay_id']} | {row['type']} | {row['value_a']} | "
                f"{row['unit_a']} | {row['time_a']} | {row['value_b']} | "
                f"{row['unit_b']} | {row['time_b']} | {row['claim_text']} |"
            )
    lab_pct = status_lab["lab_caveat_count"] / full_stay_count if full_stay_count else 0
    lines.extend(
        [
            "",
            "## E. Labs-stub effect and clustered bootstrap",
            "",
            f"The labs stub adds NO_LABS for {status_lab['lab_caveat_count']} / {full_stay_count} FULL VAL stays ({_fmt_rate(lab_pct)}). NO_LABS alone does not cause LOW_CONFIDENCE; it results in VERIFIED_WITH_CAVEATS when scores pass the confidence thresholds and no other caveat applies. FULL VAL statuses among stays with NO_LABS: "
            + ", ".join(
                f"{status}={count}"
                for status, count in sorted(status_lab["lab_stub_status"].items())
            )
            + ".",
            "",
            "Top-1 accuracy difference is VERIFIED_WITH_CAVEATS minus LOW_CONFIDENCE. Bootstrap resamples subject_id clusters with replacement (200 replicates, seed 42).",
            "",
            "| Caveats-group accuracy | Low-confidence accuracy | Difference | Clustered bootstrap 95% CI |",
            "| ---: | ---: | ---: | ---: |",
            f"| {_fmt_rate(float(bootstrap['caveats_accuracy']))} | "
            f"{_fmt_rate(float(bootstrap['insufficient_accuracy']))} | "
            f"{_fmt_rate(float(bootstrap['observed_difference']))} | "
            f"[{_fmt_rate(float(bootstrap['ci_low']))}, {_fmt_rate(float(bootstrap['ci_high']))}] |",
            "",
        ]
    )
    return "\n".join(lines)


def run_audit() -> None:
    full_stays = workflow_eval.select_stays("full")
    demo_stays = workflow_eval.select_stays("demo")
    labels = {
        "full": {
            int(row.stay_id): str(row.category)
            for row in full_stays.itertuples()
        },
        "demo": {
            int(row.stay_id): str(row.category)
            for row in demo_stays.itertuples()
        },
    }

    full_contexts = load_encounters(
        [int(value) for value in full_stays["stay_id"]],
        "full",
    )
    demo_contexts = load_encounters(
        [int(value) for value in demo_stays["stay_id"]],
        "demo",
    )
    full_predictions = predict_many(full_contexts, "full")
    demo_predictions = predict_many(demo_contexts, "demo")
    full_results = run_contexts(
        full_contexts,
        "full",
        verify=True,
        prediction_results=full_predictions,
    )
    demo_results = run_contexts(
        demo_contexts,
        "demo",
        verify=True,
        prediction_results=demo_predictions,
    )

    full_details = [
        detail
        for context, result in zip(full_contexts, full_results)
        for detail in conflict_details(context, result)
    ]
    demo_details = [
        detail
        for context, result in zip(demo_contexts, demo_results)
        for detail in conflict_details(context, result)
    ]
    rng = np.random.default_rng(SEED)
    selected_demo: dict[str, list[dict[str, Any]]] = {}
    for kind in AUDIT_KINDS:
        candidates = [row for row in demo_details if row["kind"] == kind]
        sample_size = min(30, len(candidates))
        indices = (
            sorted(rng.choice(len(candidates), size=sample_size, replace=False))
            if sample_size
            else []
        )
        selected_demo[kind] = [candidates[int(index)] for index in indices]

    full_accuracy = status_caveat_accuracy(
        full_contexts,
        full_predictions,
        full_results,
        labels["full"],
    )
    demo_accuracy = status_caveat_accuracy(
        demo_contexts,
        demo_predictions,
        demo_results,
        labels["demo"],
    )
    full_trigger_rows = trigger_rows(
        full_contexts,
        full_predictions,
        full_results,
        labels["full"],
    )
    bootstrap = clustered_status_accuracy_ci(full_trigger_rows)
    status_lab = _status_and_lab_summary(full_results)
    report = build_report(
        full_details,
        demo_details,
        selected_demo,
        full_accuracy,
        demo_accuracy,
        status_lab,
        bootstrap,
        len(full_contexts),
        len(demo_contexts),
    )
    output_path = ROOT / "outputs" / "verifier_audit.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(
        "Verifier audit written: "
        f"FULL VAL={len(full_contexts)} stays; DEMO={len(demo_contexts)} stays; "
        f"FULL events={sum(row.get('event_count', 1) for row in full_details)}."
    )


if __name__ == "__main__":
    run_audit()
