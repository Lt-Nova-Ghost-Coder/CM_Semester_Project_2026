import json
import sys
import unittest
from datetime import datetime, timedelta
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agents import labs, text, verifier, vitals, workflow  # noqa: E402
from agents.coordinator import coordinate  # noqa: E402
from agents.evidence import make_evidence  # noqa: E402
from agents.intake import (  # noqa: E402
    EncounterContext,
    enforce_cutoff,
    keep_strictly_prior,
)
from agents.reporting import render_json  # noqa: E402
from agents.schemas import Candidate, Claim, NodeOutput, validate_result_payload  # noqa: E402


class AgentWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.intime = datetime(2020, 1, 1, 12, 0)
        self.cutoff = self.intime + timedelta(hours=2)
        triage_row = {
            "source_table": "triage",
            "source_id": "triage:1:1",
            "time": self.intime.isoformat(),
            "values": {
                "chiefcomplaint": "denies chest pain",
                "temperature": 98.6,
                "heartrate": 72,
                "resprate": 16,
                "o2sat": 98,
                "sbp": 120,
                "dbp": 80,
            },
            "subject_id": 11,
        }
        vitals_row = {
            "source_table": "vitalsign",
            "source_id": "vitalsign:1:1",
            "time": (self.intime + timedelta(minutes=30)).isoformat(),
            "values": {
                "temperature": 98.4,
                "heartrate": 70,
                "resprate": 16,
                "o2sat": 98,
                "sbp": 118,
                "dbp": 78,
            },
            "subject_id": 11,
        }
        self.context = EncounterContext(
            stay_id=1,
            subject_id=11,
            split="val",
            intime=self.intime,
            cutoff_time=self.cutoff,
            features={"age_at_intime": 40.0, "gender": "F"},
            triage_rows=[triage_row],
            vitals_rows=[vitals_row],
            prior_admissions=[],
            prior_ed_stays=[],
            prior_diagnoses=[],
            prior_meds=[],
            source_rows={
                ("triage", triage_row["source_id"]): triage_row,
                ("vitalsign", vitals_row["source_id"]): vitals_row,
            },
            data_sources=["synthetic.parquet"],
        )

    def test_cutoff_and_strict_history_filters(self) -> None:
        rows = [
            {"time": self.intime.isoformat(), "value": "at intake"},
            {"time": self.cutoff.isoformat(), "value": "at cutoff"},
            {
                "time": (self.cutoff + timedelta(seconds=1)).isoformat(),
                "value": "after cutoff",
            },
            {
                "time": (self.intime - timedelta(seconds=1)).isoformat(),
                "value": "before intake",
            },
        ]
        kept = enforce_cutoff(rows, self.intime, self.cutoff)
        self.assertEqual([row["value"] for row in kept], ["at intake", "at cutoff"])
        prior = keep_strictly_prior(rows, self.intime)
        self.assertEqual([row["value"] for row in prior], ["before intake"])

    def test_claim_without_evidence_is_rejected(self) -> None:
        claim = Claim("unsupported", "synthetic unsupported claim", [])
        output = NodeOutput("labs", "NOT_AVAILABLE", [], ["lab features not loaded"])
        outcome = verifier.verify_claims(
            self.context,
            [claim],
            [],
            [Candidate("NEURO", 0.8), Candidate("OTHER", 0.1)],
            [output],
        )
        self.assertEqual(len(outcome.rejected_claims), 1)
        self.assertEqual(outcome.rejected_claims[0]["check"], "provenance")

    def test_verifier_assigns_timeline_check_to_late_evidence(self) -> None:
        evidence = make_evidence(
            "triage",
            "triage:1:1",
            self.intime.isoformat(),
            "synthetic",
            1,
        )
        evidence = replace(
            evidence,
            time=(self.cutoff + timedelta(seconds=1)).isoformat(),
        )
        outcome = verifier.verify_claims(
            self.context,
            [Claim("late", "synthetic late claim", [evidence.evidence_id])],
            [evidence],
            [Candidate("NEURO", 0.8), Candidate("OTHER", 0.1)],
            [],
        )
        self.assertEqual(outcome.rejected_claims[0]["check"], "timeline")

    def test_verifier_assigns_missing_input_check(self) -> None:
        evidence = make_evidence(
            "availability",
            "lab_features.parquet",
            None,
            "lab_features",
            "not_loaded",
            flag="MISSING",
        )
        outcome = verifier.verify_claims(
            self.context,
            [Claim("missing", "synthetic missing input", [evidence.evidence_id])],
            [evidence],
            [Candidate("NEURO", 0.8), Candidate("OTHER", 0.1)],
            [],
        )
        self.assertEqual(outcome.rejected_claims[0]["check"], "missing-input")

    def test_missing_key_sources_force_insufficient_evidence(self) -> None:
        missing_context = EncounterContext(
            stay_id=2,
            subject_id=22,
            split="val",
            intime=self.intime,
            cutoff_time=self.cutoff,
            features={},
            triage_rows=[],
            vitals_rows=[],
            prior_admissions=[],
            prior_ed_stays=[],
            prior_diagnoses=[],
            prior_meds=[],
            source_rows={},
        )
        output = NodeOutput("text", "NO_FINDINGS", [], ["chief complaint missing"])
        outcome = verifier.verify_claims(
            missing_context,
            [],
            [],
            [Candidate("NEURO", 0.8), Candidate("OTHER", 0.1)],
            [output],
        )
        self.assertEqual(outcome.verification_status, "VERIFIED_WITH_CAVEATS")
        self.assertEqual(
            set(outcome.caveats),
            {"NO_LABS", "NO_VITALS_IN_WINDOW", "NO_COMPLAINT_CONCEPTS"},
        )

    def test_low_score_uses_low_confidence_status(self) -> None:
        outcome = verifier.verify_claims(
            self.context,
            [],
            [],
            [Candidate("NEURO", 0.34), Candidate("OTHER", 0.1)],
            [NodeOutput("labs", "NOT_AVAILABLE", [], [])],
        )
        self.assertEqual(outcome.verification_status, "LOW_CONFIDENCE")

    def test_invalid_measurement_is_counted_not_compared(self) -> None:
        self.context.triage_rows[0]["values"]["heartrate"] = None
        vital_output = vitals.run(self.context)
        outputs, claims = coordinate(
            self.context,
            [vital_output],
            [Candidate("CARDIAC_CIRC", 0.8), Candidate("OTHER", 0.1)],
            {},
        )
        coordinator = next(output for output in outputs if output.node == "coordinator")
        self.assertIn("not_comparable:hr:1", coordinator.notes)
        self.assertFalse(
            any(
                claim.kind in {"change_over_time", "implausible_discordance"}
                and " hr " in claim.text
                for claim in claims
            )
        )

    def test_latest_discordant_pair_is_cited_and_classified(self) -> None:
        self.context.triage_rows[0]["values"]["heartrate"] = 72
        first_window = self.context.vitals_rows[0]
        first_window["values"]["heartrate"] = 120
        latest_time = self.intime + timedelta(minutes=60)
        latest_row = {
            "source_table": "vitalsign",
            "source_id": "vitalsign:latest",
            "time": latest_time.isoformat(),
            "values": {"heartrate": 250},
            "subject_id": 11,
        }
        self.context.vitals_rows.append(latest_row)
        self.context.source_rows[("vitalsign", latest_row["source_id"])] = latest_row
        outputs, claims = coordinate(
            self.context,
            [vitals.run(self.context)],
            [Candidate("CARDIAC_CIRC", 0.8), Candidate("OTHER", 0.1)],
            {},
        )
        discordance = next(
            claim for claim in claims if claim.kind == "implausible_discordance"
        )
        findings = {
            item.evidence_id: item
            for output in outputs
            for item in output.findings
        }
        cited = [findings[identifier] for identifier in discordance.evidence_ids]
        self.assertEqual([item.source_table for item in cited], ["triage", "vitalsign"])
        self.assertEqual(cited[1].source_id, "vitalsign:latest")
        self.assertIn("250.0 bpm", discordance.text)
        self.assertIn("at 2020-01-01T13:00:00", discordance.text)

    def test_plausible_flag_change_is_kept_as_note(self) -> None:
        self.context.triage_rows[0]["values"]["heartrate"] = 72
        self.context.vitals_rows[0]["values"]["heartrate"] = 120
        self.context.vitals_rows[0]["values"]["resprate"] = 22
        _, claims = coordinate(
            self.context,
            [vitals.run(self.context)],
            [Candidate("CARDIAC_CIRC", 0.8), Candidate("OTHER", 0.1)],
            {},
        )
        change = next(claim for claim in claims if claim.kind == "change_over_time")
        self.assertIn(
            "may reflect clinical change or treatment; not an inconsistency",
            change.text,
        )

    def test_only_implausible_discordance_is_downgraded(self) -> None:
        self.context.triage_rows[0]["values"]["heartrate"] = 72
        self.context.vitals_rows[0]["values"]["heartrate"] = 120
        self.context.vitals_rows[0]["values"]["resprate"] = 22
        latest_row = {
            "source_table": "vitalsign",
            "source_id": "vitalsign:latest",
            "time": (self.intime + timedelta(minutes=60)).isoformat(),
            "values": {"heartrate": 250},
            "subject_id": 11,
        }
        self.context.vitals_rows.append(latest_row)
        self.context.source_rows[("vitalsign", latest_row["source_id"])] = latest_row
        candidates = [Candidate("CARDIAC_CIRC", 0.8), Candidate("OTHER", 0.1)]
        outputs, claims = coordinate(
            self.context, [vitals.run(self.context)], candidates, {}
        )
        findings = [item for output in outputs for item in output.findings]
        outcome = verifier.verify_claims(
            self.context, claims, findings, candidates, outputs
        )
        self.assertEqual(len(outcome.downgraded_claims), 1)
        self.assertEqual(
            [entry["original_kind"] for entry in outcome.downgraded_claims],
            ["implausible_discordance"],
        )
        downgraded = outcome.downgraded_claims[0]
        self.assertEqual(downgraded["claim"].kind, "note")
        self.assertEqual(
            downgraded["reason"],
            "Change exceeds the screening rate limit; may be a measurement error "
            "or the effect of treatment; shown as a note, not as an error.",
        )
        self.assertTrue(
            any(claim.kind == "change_over_time" for claim in outcome.kept_claims)
        )

    def test_fever_mismatch_is_a_separate_note_kind(self) -> None:
        self.context.triage_rows[0]["values"]["chiefcomplaint"] = "fever"
        _, claims = coordinate(
            self.context,
            [text.run(self.context), vitals.run(self.context)],
            [Candidate("INFECTION_FEVER", 0.8), Candidate("OTHER", 0.1)],
            {},
        )
        mismatch = next(
            claim
            for claim in claims
            if claim.kind == "complaint_objective_mismatch"
        )
        self.assertIn("98.4 °F", mismatch.text)
        self.assertIn("2020-01-01T12:30:00", mismatch.text)

    def test_missing_labs_are_reported_as_missing(self) -> None:
        output = labs.run(self.context, "demo")
        self.assertEqual(output.status, "SOURCE_UNAVAILABLE")
        self.assertTrue(output.notes[0].startswith("laboratory source is unavailable"))
        self.assertEqual(output.findings, [])
        coordinated, claims = coordinate(
            self.context,
            [output],
            [Candidate("NEURO", 0.8), Candidate("OTHER", 0.1)],
            {},
        )
        lab_markers = [
            evidence
            for node in coordinated
            for evidence in node.findings
            if evidence.item == "lab_features"
        ]
        self.assertTrue(lab_markers)
        self.assertTrue(all(item.flag == "MISSING" for item in lab_markers))
        self.assertTrue(any(claim.kind == "missing" for claim in claims))

    def test_negated_concept_is_not_used_as_support(self) -> None:
        output = text.run(self.context)
        self.assertTrue(output.findings)
        self.assertEqual(output.findings[0].flag, "NEGATED")
        candidates = [Candidate("CARDIAC_CIRC", 0.8), Candidate("OTHER", 0.1)]
        _, claims = coordinate(self.context, [output], candidates, {})
        self.assertFalse(candidates[0].supporting_claims)
        self.assertTrue(any(claim.kind == "note" for claim in claims))

    def test_verification_preserves_candidate_ranking(self) -> None:
        candidates = [Candidate("NEURO", 0.8), Candidate("OTHER", 0.1)]
        before = [candidate.label for candidate in candidates]
        evidence = text.run(self.context).findings[0]
        verifier.verify_claims(
            self.context,
            [Claim("note", "negated concept", [evidence.evidence_id], "note")],
            [evidence],
            candidates,
            [],
        )
        self.assertEqual([candidate.label for candidate in candidates], before)

    def test_rechecks_are_capped_at_two(self) -> None:
        attempts = []

        class AlwaysRequest:
            check_requests = ["re-check vitals trend"]

        outcome, retries = workflow.run_bounded_rechecks(
            lambda: AlwaysRequest(),
            lambda request: attempts.append(request),
        )
        self.assertEqual(retries, 2)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(outcome.check_requests, ["re-check vitals trend"])

    def test_fixed_context_output_is_deterministic_and_validates(self) -> None:
        def fake_prediction(context, data_dir, **kwargs):
            return (
                [Candidate("NEURO", 0.8), Candidate("OTHER", 0.1)],
                {"triage": 1.0},
                "synthetic-model",
                None,
            )

        with patch.object(workflow.prediction, "predict", side_effect=fake_prediction):
            first = workflow._run_context(self.context, "demo", verify=True)
            second = workflow._run_context(self.context, "demo", verify=True)
        first_payload = json.loads(render_json(first))
        second_payload = json.loads(render_json(second))
        self.assertEqual(first_payload, second_payload)
        self.assertNotIn("denies chest pain", render_json(first))
        self.assertTrue(validate_result_payload(first_payload))
        with patch.object(workflow.prediction, "predict", side_effect=fake_prediction):
            unverified = workflow._run_context(self.context, "demo", verify=False)
        self.assertEqual(unverified.verification_status, "UNVERIFIED")


if __name__ == "__main__":
    unittest.main()
