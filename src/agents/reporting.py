"""JSON and template-only rendering for verified encounter results."""

from __future__ import annotations

import json
from typing import Any, Callable

from .schemas import EvidenceItem, VerifiedResult


def render_json(result: VerifiedResult) -> str:
    return json.dumps(result.to_dict(), ensure_ascii=True, sort_keys=True, indent=2)


def render_explanation(result: VerifiedResult) -> str:
    if not result.candidate_conditions:
        return "No cited supporting claims were retained."
    top = result.candidate_conditions[0]
    cited_ids = set(top.supporting_claims)
    claims = [
        claim for claim in result.kept_claims if claim.claim_id in cited_ids
    ]
    if not claims:
        return "No cited supporting claims were retained."
    return "\n".join(
        f"{claim.text} [evidence IDs: {', '.join(claim.evidence_ids)}]"
        for claim in claims
    )


def llm_explain_hook(
    evidence_items: list[EvidenceItem],
    *,
    enabled: bool = False,
    local_model: Callable[[list[dict[str, Any]]], str] | None = None,
) -> str | None:
    if not enabled:
        return None
    if local_model is None:
        raise ValueError("Enabled local explanation requires a local model callable.")
    evidence_payload = [
        {
            "evidence_id": item.evidence_id,
            "source_table": item.source_table,
            "source_id": item.source_id,
            "time": item.time,
            "item": item.item,
            "value": item.value,
            "unit": item.unit,
            "flag": item.flag,
        }
        for item in evidence_items
    ]
    return local_model(evidence_payload)
