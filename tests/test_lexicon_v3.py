import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents.text import normalize_abbreviations, parse_text, parse_text_v2  # noqa: E402


class LexiconV3Tests(unittest.TestCase):
    def test_abbreviations_normalize_before_concept_matching(self) -> None:
        normalized = normalize_abbreviations("ABD pain, SOB, CP, N/V/D, h/a, LBP, ETOH, SI, AMS, UTI, CVA, HTN, DM")
        for expected in (
            "abdominal pain",
            "shortness of breath",
            "chest pain",
            "vomiting diarrhea",
            "headache",
            "lower back pain",
            "alcohol",
            "suicidal ideation",
            "altered mental status",
            "urinary symptoms",
            "stroke",
            "hypertension",
            "diabetes",
        ):
            self.assertIn(expected, normalized)
        concepts = {concept for concept, _, _, _ in parse_text("N/V/D, SOB, and CP")}
        self.assertIn("vomiting_diarrhea", concepts)
        self.assertIn("shortness_of_breath", concepts)
        self.assertIn("chest_pain", concepts)

    def test_separate_pain_skin_urinary_and_wound_concepts(self) -> None:
        cases = {
            "arm pain": "limb_pain",
            "leg pain": "limb_pain",
            "back pain": "back_pain",
            "rash": "rash_skin",
            "urinary frequency": "urinary_symptoms",
            "laceration": "wound_laceration",
            "fall": "fall",
            "fatigue and weakness": "weakness_fatigue",
            "vomiting and diarrhea": "vomiting_diarrhea",
            "anemia": "bleeding_anemia",
        }
        for complaint, expected in cases.items():
            with self.subTest(complaint=complaint):
                concepts = {item[0] for item in parse_text(complaint)}
                self.assertIn(expected, concepts)
        self.assertNotIn("back_pain", {item[0] for item in parse_text("leg pain")})

    def test_abbreviation_offsets_are_reproducible_after_normalization(self) -> None:
        first = parse_text("CP")
        second = parse_text("cp")
        self.assertEqual(first, second)
        self.assertEqual(first[0][0], "chest_pain")

    def test_v2_parser_remains_available_for_coverage_comparison(self) -> None:
        self.assertFalse(parse_text_v2("CP"))
        self.assertTrue(parse_text("CP"))


if __name__ == "__main__":
    unittest.main()
