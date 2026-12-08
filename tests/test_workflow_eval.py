import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
EVAL_SPEC = importlib.util.spec_from_file_location(
    "workflow_eval", ROOT / "src" / "04_workflow_eval.py"
)
assert EVAL_SPEC is not None and EVAL_SPEC.loader is not None
workflow_eval = importlib.util.module_from_spec(EVAL_SPEC)
EVAL_SPEC.loader.exec_module(workflow_eval)
SCORE_SPEC = importlib.util.spec_from_file_location(
    "score_review", ROOT / "src" / "05_score_review.py"
)
assert SCORE_SPEC is not None and SCORE_SPEC.loader is not None
score_review = importlib.util.module_from_spec(SCORE_SPEC)
SCORE_SPEC.loader.exec_module(score_review)


class WorkflowEvaluationTests(unittest.TestCase):
    def test_selective_metrics_use_top_score_threshold(self) -> None:
        rows = [
            {
                "status": "VERIFIED",
                "true_category": "NEURO",
                "predicted_category": "NEURO",
                "top3_labels": ["NEURO", "OTHER", "MSK"],
                "top1_score": 0.8,
            },
            {
                "status": "INSUFFICIENT_EVIDENCE",
                "true_category": "OTHER",
                "predicted_category": "NEURO",
                "top3_labels": ["NEURO", "OTHER", "MSK"],
                "top1_score": 0.4,
            },
        ]
        by_status, selective = workflow_eval.full_status_and_selective_metrics(rows)
        self.assertEqual(by_status["VERIFIED"]["top1"], 1.0)
        threshold_045 = next(row for row in selective if row["threshold"] == 0.45)
        self.assertEqual(threshold_045["stays"], 1)
        self.assertEqual(threshold_045["top1"], 1.0)

    def test_lexicon_coverage_compares_v2_to_static_v3_without_mutation(self) -> None:
        original_patterns = dict(workflow_eval.text_module.CONCEPT_PATTERNS)
        original_categories = dict(workflow_eval.text_module.CONCEPT_CATEGORIES)
        complaints = [
            ("abd pain", "GI_ABDOMINAL"),
            *[("unmatched phrase", "OTHER") for _ in range(99)],
        ]
        summary = workflow_eval.text_coverage_summary(complaints, complaints[:1])
        self.assertEqual(summary["full"]["before"], 0.0)
        self.assertEqual(summary["full"]["after"], 0.01)
        self.assertEqual(
            summary["full"]["by_category"]["GI_ABDOMINAL"]["rate"],
            1.0,
        )
        self.assertEqual(original_patterns, workflow_eval.text_module.CONCEPT_PATTERNS)
        self.assertEqual(original_categories, workflow_eval.text_module.CONCEPT_CATEGORIES)

    def test_cluster_bootstrap_is_deterministic_and_clustered(self) -> None:
        frame = pd.DataFrame(
            {
                "stay_id": ["a", "a", "b", "c"],
                "unsupported": [0, 0, 1, 1],
            }
        )
        first = score_review.clustered_bootstrap_rate(frame, resamples=200)
        second = score_review.clustered_bootstrap_rate(frame, resamples=200)
        self.assertEqual(first, second)
        self.assertEqual(first[0], 0.5)
        self.assertLessEqual(first[1], first[0])
        self.assertGreaterEqual(first[2], first[0])

    def test_scoring_script_reports_system_rates_and_agreement(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sheet = root / "review.csv"
            key = root / "key.csv"
            report = root / "score.md"
            pd.DataFrame(
                {
                    "stay_id": ["1", "1", "2", "2"],
                    "system_blinded": ["A", "B", "A", "B"],
                    "reviewer_supported": ["yes", "no", "no", "yes"],
                    "reviewer2_supported": ["yes", "no", "no", "yes"],
                }
            ).to_csv(sheet, index=False)
            pd.DataFrame(
                {
                    "system_blinded": ["A", "B"],
                    "system": ["single_pass", "workflow_verified"],
                }
            ).to_csv(key, index=False)
            result = score_review.score_review(sheet, key, report)
            self.assertEqual(len(result["systems"]), 2)
            self.assertEqual(result["cohen_kappa"], 1.0)
            self.assertTrue(report.is_file())


if __name__ == "__main__":
    unittest.main()
