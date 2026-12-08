import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location(
    "verifier_audit", ROOT / "src" / "06_verifier_audit.py"
)
assert SPEC is not None and SPEC.loader is not None
verifier_audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier_audit)


class VerifierAuditTests(unittest.TestCase):
    def test_event_aggregation_reports_count_and_value_quantiles(self) -> None:
        rows = [
            {
                "kind": "implausible_discordance",
                "type": "hr",
                "difference": difference,
            }
            for difference in (2.0, 4.0, 10.0, None)
        ]
        result = verifier_audit.aggregate_conflicts(rows)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["count"], 4)
        self.assertEqual(result[0]["difference_n"], 3)
        self.assertEqual(result[0]["median"], 4.0)
        self.assertEqual(result[0]["q25"], 3.0)
        self.assertEqual(result[0]["q75"], 7.0)

    def test_kind_summary_counts_not_comparable_pairs(self) -> None:
        rows = [
            {"kind": "change_over_time"},
            {"kind": "not_comparable", "event_count": 3},
        ]
        summary = verifier_audit.kind_summary(rows)
        counts = {row["kind"]: row["count"] for row in summary}
        self.assertEqual(counts["change_over_time"], 1)
        self.assertEqual(counts["not_comparable"], 3)

    def test_accuracy_groups_cover_status_and_caveat_codes(self) -> None:
        contexts = [SimpleNamespace(stay_id=1), SimpleNamespace(stay_id=2)]
        predictions = [
            ([SimpleNamespace(label="NEURO")],),
            ([SimpleNamespace(label="OTHER")],),
        ]
        results = [
            SimpleNamespace(
                verification_status="LOW_CONFIDENCE",
                caveats={"NO_LABS", "NO_VITALS_IN_WINDOW"},
            ),
            SimpleNamespace(
                verification_status="VERIFIED_WITH_CAVEATS",
                caveats={"NO_LABS"},
            ),
        ]
        rows = verifier_audit.status_caveat_accuracy(
            contexts,
            predictions,
            results,
            {1: "NEURO", 2: "NEURO"},
        )
        values = {row["group"]: row for row in rows}
        self.assertEqual(values["LOW_CONFIDENCE"]["stays"], 1)
        self.assertEqual(values["NO_VITALS_IN_WINDOW"]["stays"], 1)
        self.assertEqual(values["NO_LABS"]["stays"], 2)
        self.assertEqual(values["NO_CAVEAT_BESIDES_NO_LABS"]["stays"], 1)

    def test_trigger_overlap_and_no_trigger_metrics(self) -> None:
        flags = {trigger: False for trigger in verifier_audit.TRIGGER_ORDER}
        rows = [
            {
                "triggers": {**flags, "labs unavailable": True},
                "true_category": "NEURO",
                "top1": "NEURO",
                "top3": ["NEURO"],
            },
            {
                "triggers": dict(flags),
                "true_category": "OTHER",
                "top1": "NEURO",
                "top3": ["NEURO", "OTHER"],
            },
        ]
        metrics, overlaps = verifier_audit.trigger_summary(rows)
        labs = next(row for row in metrics if row["name"] == "labs unavailable")
        no_trigger = next(row for row in metrics if row["name"] == "no listed trigger")
        self.assertEqual(labs["count"], 1)
        self.assertEqual(labs["top1"], 1.0)
        self.assertEqual(no_trigger["count"], 1)
        self.assertEqual(no_trigger["top3"], 1.0)
        self.assertEqual(sum(row["count"] for row in overlaps), 2)

    def test_subject_cluster_bootstrap_is_reproducible(self) -> None:
        rows = [
            {
                "subject_id": 1,
                "status": "VERIFIED_WITH_CAVEATS",
                "true_category": "NEURO",
                "top1": "NEURO",
            },
            {
                "subject_id": 2,
                "status": "LOW_CONFIDENCE",
                "true_category": "OTHER",
                "top1": "NEURO",
            },
            {
                "subject_id": 3,
                "status": "VERIFIED_WITH_CAVEATS",
                "true_category": "OTHER",
                "top1": "OTHER",
            },
            {
                "subject_id": 4,
                "status": "LOW_CONFIDENCE",
                "true_category": "NEURO",
                "top1": "NEURO",
            },
        ]
        first = verifier_audit.clustered_status_accuracy_ci(rows, resamples=200)
        second = verifier_audit.clustered_status_accuracy_ci(rows, resamples=200)
        self.assertEqual(first, second)
        self.assertEqual(first["observed_difference"], 0.5)
        self.assertEqual(first["resamples"], 200)


if __name__ == "__main__":
    unittest.main()
