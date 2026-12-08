"""Fixed state machine for cutoff-bounded single-encounter assessment."""

from __future__ import annotations

import copy
import time
from typing import Any, Callable

from . import history, labs, prediction, text, verifier, vitals
from .coordinator import WORKFLOW_VERSION, coordinate
from .intake import EncounterContext, EncounterReader, load_encounter
from .schemas import Candidate, Claim, NodeOutput, VerifiedResult


MAX_RETRIES = 2


def run_bounded_rechecks(
    verify: Callable[[], Any],
    retry: Callable[[str], None],
    *,
    max_retries: int = MAX_RETRIES,
) -> tuple[Any, int]:
    if max_retries < 0:
        raise ValueError("max_retries cannot be negative.")
    outcome = verify()
    retry_count = 0
    while outcome.check_requests and retry_count < max_retries:
        retry(outcome.check_requests[0])
        retry_count += 1
        outcome = verify()
    return outcome, retry_count


def _action(
    action_log: list[dict[str, Any]],
    event: str,
    **details: Any,
) -> None:
    action_log.append(
        {"step": len(action_log) + 1, "event": event, **details}
    )


def _run_context(
    context: EncounterContext,
    data_dir: str,
    verify: bool,
    prediction_result: prediction.PredictionResult | None = None,
    lab_output: NodeOutput | None = None,
    allow_synthetic: bool = False,
) -> VerifiedResult:
    action_log: list[dict[str, Any]] = []
    _action(action_log, "transition", source="start", target="intake")
    intake_output = NodeOutput(
        "intake",
        "OK",
        [],
        [
            f"stay ID validated: {context.stay_id}",
            f"cutoff enforced at {context.cutoff_time.isoformat()}",
        ],
    )
    _action(action_log, "node_call", node="intake", status=intake_output.status)
    _action(action_log, "transition", source="intake", target="clinical_nodes")

    vital_output = vitals.run(context)
    if lab_output is None:
        lab_output = labs.run(context, data_dir)
    text_output = text.run(context)
    history_output = history.run(context)
    if prediction_result is None:
        decision = prediction.predict(
            context,
            data_dir,
            lab_output=lab_output,
            allow_synthetic=allow_synthetic,
        )
    else:
        decision = copy.deepcopy(prediction_result)
    candidates, top_groups, model_version, contribution_note = decision
    selected_model = getattr(decision, "selected_model", "S3")
    selection_reason = getattr(
        decision,
        "selection_reason",
        "laboratory routing metadata unavailable; retained S3",
    )
    available_lab_tests = int(getattr(decision, "available_lab_tests", 0))
    laboratory_incorporated = bool(
        getattr(decision, "laboratory_incorporated", selected_model == "S4")
    )
    workflow_status = str(getattr(decision, "workflow_status", "OK"))
    fallback_reason = getattr(decision, "fallback_reason", None)
    manifest_alignment = getattr(
        decision, "feature_manifest_alignment", "unavailable"
    )
    probabilities_valid = bool(getattr(decision, "probabilities_valid", False))
    prediction_notes = [
        "top-five candidates ordered by model score",
        "selected_model=" + selected_model,
        "selection_reason=" + selection_reason,
        f"available_laboratory_tests={available_lab_tests}",
        "model_artifact_version=" + model_version,
        "laboratory_evidence_incorporated="
        + str(laboratory_incorporated).lower(),
        "workflow_status=" + workflow_status,
        "feature_manifest_alignment=" + manifest_alignment,
        "probabilities_valid=" + str(probabilities_valid).lower(),
    ]
    if fallback_reason:
        prediction_notes.append("fallback_reason=" + str(fallback_reason))
    if contribution_note:
        prediction_notes.append(contribution_note)
    prediction_output = NodeOutput(
        "prediction",
        "DEGRADED" if workflow_status == "DEGRADED" else "OK",
        [],
        prediction_notes,
    )
    base_outputs = [
        intake_output,
        vital_output,
        lab_output,
        text_output,
        history_output,
        prediction_output,
    ]
    for output in base_outputs:
        _action(action_log, "node_call", node=output.node, status=output.status)
    _action(
        action_log,
        "transition",
        source="clinical_nodes",
        target="coordinator",
    )
    ranking_before = [candidate.label for candidate in candidates]

    def coordinate_again() -> tuple[list[NodeOutput], list[Any]]:
        return coordinate(context, base_outputs, candidates, top_groups)

    if verify:
        current: dict[str, Any] = {}

        def verify_once() -> Any:
            outputs, generated_claims = coordinate_again()
            _action(
                action_log,
                "tool_call",
                tool="rule_table_coordinator",
                claims=len(generated_claims),
            )
            _action(action_log, "transition", source="coordinator", target="verifier")
            findings = [
                evidence
                for output in outputs
                for evidence in output.findings
            ]
            outcome = verifier.verify_claims(
                context,
                generated_claims,
                findings,
                candidates,
                outputs,
            )
            _action(
                action_log,
                "node_call",
                node="verifier",
                status=outcome.verification_status,
            )
            current["outputs"] = outputs
            current["claims"] = generated_claims
            current["outcome"] = outcome
            return outcome

        def perform_retry(request: str) -> None:
            target_node = "text" if request == "re-parse complaint negation" else "vitals"
            _action(
                action_log,
                "transition",
                source="verifier",
                target=target_node,
            )
            if request == "re-parse complaint negation":
                updated = text.run(context, recheck=True)
                base_outputs[:] = [
                    updated if item.node == "text" else item for item in base_outputs
                ]
                node = "text"
            elif request == "re-check vitals trend":
                updated = vitals.run(context)
                base_outputs[:] = [
                    updated if item.node == "vitals" else item for item in base_outputs
                ]
                node = "vitals"
            else:
                raise ValueError("Verifier requested an unsupported check.")
            _action(action_log, "retry", retry=retry_counter[0] + 1, request=request)
            _action(action_log, "tool_call", tool=f"{node}.recheck")
            _action(
                action_log,
                "transition",
                source=node,
                target="coordinator",
            )
            retry_counter[0] += 1

        retry_counter = [0]
        outcome, retries = run_bounded_rechecks(verify_once, perform_retry)
        outputs = current["outputs"]
        claims = current["claims"]
        outcome = current["outcome"]
        verifier_output = NodeOutput(
            "verifier",
            outcome.verification_status,
            [],
            [
                f"kept claims: {len(outcome.kept_claims)}",
                f"downgraded claims: {len(outcome.downgraded_claims)}",
                f"rejected claims: {len(outcome.rejected_claims)}",
                f"retries: {retries}",
            ],
        )
        outputs = outputs + [verifier_output]
        _action(action_log, "transition", source="verifier", target="reporting")
        kept_claims = outcome.kept_claims
        downgraded_claims = outcome.downgraded_claims
        rejected_claims = outcome.rejected_claims
        status = outcome.verification_status
        caveats = outcome.caveats
        uncertainty_notes = outcome.uncertainty_notes
        excluded_claim_ids = {
            entry["claim"].claim_id
            for entry in outcome.downgraded_claims + outcome.rejected_claims
            if isinstance(entry.get("claim"), Claim)
        }
        for candidate in candidates:
            downgraded_ids = [
                claim_id
                for claim_id in candidate.supporting_claims
                if claim_id in excluded_claim_ids
            ]
            candidate.supporting_claims = [
                claim_id
                for claim_id in candidate.supporting_claims
                if claim_id not in excluded_claim_ids
            ]
            candidate.opposing_or_missing_claims = list(
                dict.fromkeys(candidate.opposing_or_missing_claims + downgraded_ids)
            )
    else:
        coordinated_outputs, claims = coordinate_again()
        _action(
            action_log,
            "tool_call",
            tool="rule_table_coordinator",
            claims=len(claims),
        )
        outputs = coordinated_outputs
        findings = [item for output in outputs for item in output.findings]
        outcome = verifier.VerificationOutcome(
            kept_claims=claims,
            downgraded_claims=[],
            rejected_claims=[],
            verification_status="UNVERIFIED",
            caveats=["verification disabled; claims have not been independently checked"],
            uncertainty_notes=[],
            check_requests=[],
            timeline_violation_count=0,
        )
        kept_claims = claims
        downgraded_claims = []
        rejected_claims = []
        status = outcome.verification_status
        caveats = outcome.caveats
        uncertainty_notes = outcome.uncertainty_notes
        _action(action_log, "transition", source="coordinator", target="reporting")

    if [candidate.label for candidate in candidates] != ranking_before:
        raise AssertionError("Verification changed model candidate ranking.")
    reporting_output = NodeOutput(
        "reporting", "OK", [], ["template and JSON payload ready"]
    )
    outputs = outputs + [reporting_output]
    _action(action_log, "node_call", node="reporting", status="OK")
    _action(action_log, "transition", source="reporting", target="complete")
    return VerifiedResult(
        encounter_id=str(context.stay_id),
        assessment_cutoff=context.cutoff_time.isoformat(),
        data_sources=context.data_sources,
        agent_outputs=outputs,
        candidate_conditions=candidates,
        verification_status=status,
        caveats=caveats,
        rejected_claims=rejected_claims,
        uncertainty_notes=uncertainty_notes,
        model_version=model_version,
        workflow_version=WORKFLOW_VERSION,
        action_log=action_log,
        kept_claims=kept_claims,
        downgraded_claims=downgraded_claims,
        model_selection={
            "selected_model": selected_model,
            "selection_reason": selection_reason,
            "available_laboratory_tests": available_lab_tests,
            "model_artifact_version": model_version,
            "laboratory_evidence_incorporated": laboratory_incorporated,
            "workflow_status": workflow_status,
            "fallback_reason": fallback_reason,
            "feature_manifest_alignment": manifest_alignment,
            "probabilities_valid": probabilities_valid,
        },
    )


def run_encounter(
    stay_id: int,
    data_dir: str = "demo",
    verify: bool = True,
) -> VerifiedResult:
    context = load_encounter(stay_id, data_dir)
    return _run_context(context, data_dir, verify)


def run_batch(
    stay_ids: list[int],
    data_dir: str = "demo",
    verify: bool = True,
) -> list[VerifiedResult]:
    _, results = run_batch_with_contexts(stay_ids, data_dir, verify)
    return results


def run_batch_with_contexts(
    stay_ids: list[int],
    data_dir: str = "demo",
    verify: bool = True,
) -> tuple[list[EncounterContext], list[VerifiedResult]]:
    if not stay_ids:
        return [], []
    reader = EncounterReader(data_dir)
    try:
        contexts = reader.load_many(stay_ids)
    finally:
        reader.close()
    return contexts, run_contexts(contexts, data_dir, verify)


def run_contexts(
    contexts: list[EncounterContext],
    data_dir: str = "demo",
    verify: bool = True,
    prediction_results: list[prediction.PredictionResult] | None = None,
    lab_outputs: list[NodeOutput] | None = None,
    allow_synthetic: bool = False,
) -> list[VerifiedResult]:
    if len({context.stay_id for context in contexts}) != len(contexts):
        raise ValueError("Encounter contexts must have unique stay IDs.")
    if lab_outputs is None:
        lab_outputs = labs.run_many(contexts, data_dir)
    if len(lab_outputs) != len(contexts):
        raise ValueError("Laboratory outputs must match the encounter contexts.")
    if prediction_results is None:
        prediction_results = prediction.predict_many(
            contexts,
            data_dir,
            lab_outputs=lab_outputs,
            allow_synthetic=allow_synthetic,
        )
    if len(prediction_results) != len(contexts):
        raise ValueError("Prediction results must match the encounter contexts.")
    return [
        _run_context(
            context,
            data_dir,
            verify,
            prediction_results[index],
            lab_outputs[index],
            allow_synthetic,
        )
        for index, context in enumerate(contexts)
    ]


def result_runtime_seconds(
    stay_id: int,
    data_dir: str = "demo",
    verify: bool = True,
) -> tuple[VerifiedResult, float]:
    started = time.perf_counter()
    result = run_encounter(stay_id, data_dir, verify)
    return result, time.perf_counter() - started
