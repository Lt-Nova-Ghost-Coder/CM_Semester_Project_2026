"""Typed workflow records with explicit JSON validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


VERIFICATION_STATUSES = {
    "VERIFIED",
    "VERIFIED_WITH_CAVEATS",
    "LOW_CONFIDENCE",
    "UNVERIFIED",
}


@dataclass
class EvidenceItem:
    evidence_id: str
    source_table: str
    source_id: str
    time: str | None
    item: str
    value: Any
    unit: str | None = None
    flag: str | None = None
    offset_start: int | None = None
    offset_end: int | None = None
    available_time: str | None = None
    item_id: int | None = None
    reference_range_lower: float | None = None
    reference_range_upper: float | None = None
    provenance: str | None = None

    def __post_init__(self) -> None:
        if not self.evidence_id or not self.source_table or not self.source_id:
            raise ValueError("Evidence requires a stable ID and source provenance.")
        if not self.item:
            raise ValueError("Evidence item name cannot be empty.")


@dataclass
class Claim:
    claim_id: str
    text: str
    evidence_ids: list[str] = field(default_factory=list)
    kind: str = "support"

    def __post_init__(self) -> None:
        if not self.claim_id or not self.text:
            raise ValueError("Claims require an ID and template text.")
        if self.kind not in {
            "support",
            "oppose",
            "missing",
            "note",
            "change_over_time",
            "implausible_discordance",
            "complaint_objective_mismatch",
        }:
            raise ValueError(f"Unknown claim kind: {self.kind}")


@dataclass
class NodeOutput:
    node: str
    status: str
    findings: list[EvidenceItem] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class Candidate:
    label: str
    model_score: float
    calibrated_probability: float | None = None
    supporting_claims: list[str] = field(default_factory=list)
    opposing_or_missing_claims: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.label:
            raise ValueError("Candidate label cannot be empty.")
        if not 0.0 <= float(self.model_score) <= 1.0:
            raise ValueError("Model score must be within [0, 1].")
        if self.calibrated_probability is not None and not (
            0.0 <= float(self.calibrated_probability) <= 1.0
        ):
            raise ValueError("Calibrated probability must be within [0, 1].")


@dataclass
class VerifiedResult:
    encounter_id: str
    assessment_cutoff: str
    data_sources: list[str]
    agent_outputs: list[NodeOutput]
    candidate_conditions: list[Candidate]
    verification_status: str
    caveats: list[str]
    rejected_claims: list[dict[str, Any]]
    uncertainty_notes: list[str]
    model_version: str
    workflow_version: str
    action_log: list[dict[str, Any]]
    kept_claims: list[Claim] = field(default_factory=list)
    downgraded_claims: list[dict[str, Any]] = field(default_factory=list)
    model_selection: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.verification_status not in VERIFICATION_STATUSES:
            raise ValueError("Invalid verification_status.")
        if not self.encounter_id or not self.assessment_cutoff:
            raise ValueError("Encounter ID and assessment cutoff are required.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "VerifiedResult":
        required = {
            "encounter_id",
            "assessment_cutoff",
            "data_sources",
            "agent_outputs",
            "candidate_conditions",
            "verification_status",
            "caveats",
            "rejected_claims",
            "uncertainty_notes",
            "model_version",
            "workflow_version",
            "action_log",
        }
        missing = required - set(payload)
        if missing:
            raise ValueError("VerifiedResult is missing required fields.")
        outputs = [
            NodeOutput(
                node=str(item["node"]),
                status=str(item["status"]),
                findings=[EvidenceItem(**finding) for finding in item.get("findings", [])],
                notes=[str(note) for note in item.get("notes", [])],
            )
            for item in payload["agent_outputs"]
        ]
        candidates = [Candidate(**item) for item in payload["candidate_conditions"]]
        kept = [Claim(**item) for item in payload.get("kept_claims", [])]
        downgraded = list(payload.get("downgraded_claims", []))
        return cls(
            encounter_id=str(payload["encounter_id"]),
            assessment_cutoff=str(payload["assessment_cutoff"]),
            data_sources=list(payload["data_sources"]),
            agent_outputs=outputs,
            candidate_conditions=candidates,
            verification_status=str(payload["verification_status"]),
            caveats=list(payload["caveats"]),
            rejected_claims=list(payload["rejected_claims"]),
            uncertainty_notes=list(payload["uncertainty_notes"]),
            model_version=str(payload["model_version"]),
            workflow_version=str(payload["workflow_version"]),
            action_log=list(payload["action_log"]),
            kept_claims=kept,
            downgraded_claims=downgraded,
            model_selection=dict(payload.get("model_selection", {})),
        )


def validate_result_payload(payload: dict[str, Any]) -> bool:
    result = VerifiedResult.from_dict(payload)
    if result.to_dict().get("verification_status") not in VERIFICATION_STATUSES:
        raise ValueError("Serialized result failed schema validation.")
    return True
