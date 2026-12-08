"""Rule-based complaint concepts; only concept keys and offsets leave this node."""

from __future__ import annotations

import re

from .evidence import make_evidence
from .intake import EncounterContext
from .schemas import NodeOutput


V2_CONCEPT_PATTERNS = {
    "chest_pain": (r"\bchest\s+pain\b",),
    "shortness_of_breath": (
        r"\bshortness\s+of\s+breath\b",
        r"\bbreathless(?:ness)?\b",
        r"\bdys+pnea\b",
    ),
    "abdominal_pain": (r"\b(?:abdominal|stomach)\s+pain\b", r"\bbelly\s+pain\b"),
    "headache": (r"\bheadaches?\b", r"\bmigraine\b"),
    "fever": (r"\bfever(?:s|ish)?\b", r"\bfebrile\b"),
    "vomiting": (r"\bvomit(?:ing|ed|s)?\b", r"\bemesis\b"),
    "dizziness": (r"\bdizz(?:y|iness)\b", r"\bvertigo\b"),
    "syncope": (r"\bsyncope\b", r"\bfaint(?:ed|ing)?\b"),
    "back_pain": (r"\bback\s+pain\b",),
    "injury": (r"\binjur(?:y|ies|ed)\b",),
    "fall": (r"\bfalls?\b", r"\bfell\b", r"\bfalling\b"),
    "laceration": (r"\blacerations?\b", r"\blacerated\b"),
    "weakness": (r"\bweakness\b", r"\bweak\b"),
    "altered_mental_status": (
        r"\baltered\s+mental\s+status\b",
        r"\bconfusion\b",
        r"\bconfused\b",
    ),
    "alcohol": (r"\balcohol(?:\s+use|\s+intoxication)?\b", r"\bdrunk\b"),
    "depression_suicidal_ideation": (
        r"\bdepression\b",
        r"\bsuicid(?:al|e)\b",
        r"\bself[- ]harm\b",
        r"\bsi\b",
    ),
    "cough": (r"\bcough(?:ing)?\b",),
    "palpitations": (r"\bpalpitations?\b",),
    "nausea": (r"\bnausea\b", r"\bnauseated\b"),
    "diarrhea": (r"\bdiarrh(?:ea|o?ea)\b",),
    "seizure": (r"\bseizures?\b", r"\bconvulsions?\b"),
    "dysuria": (r"\bdysuria\b", r"\bpainful\s+urination\b"),
}
V2_CONCEPT_CATEGORIES = {
    "chest_pain": ("CARDIAC_CIRC",),
    "shortness_of_breath": ("RESPIRATORY",),
    "abdominal_pain": ("GI_ABDOMINAL",),
    "headache": ("NEURO",),
    "fever": ("INFECTION_FEVER",),
    "vomiting": ("GI_ABDOMINAL",),
    "dizziness": ("NEURO",),
    "syncope": ("NEURO", "CARDIAC_CIRC"),
    "back_pain": ("MSK",),
    "injury": ("INJURY",),
    "fall": ("INJURY",),
    "laceration": ("INJURY",),
    "weakness": ("NEURO",),
    "altered_mental_status": ("NEURO",),
    "alcohol": ("PSYCH_SUBSTANCE",),
    "depression_suicidal_ideation": ("PSYCH_SUBSTANCE",),
    "cough": ("RESPIRATORY",),
    "palpitations": ("CARDIAC_CIRC",),
    "nausea": ("GI_ABDOMINAL",),
    "diarrhea": ("GI_ABDOMINAL",),
    "seizure": ("NEURO",),
    "dysuria": ("GU_RENAL",),
}

CONCEPT_PATTERNS: dict[str, tuple[str, ...]] = {
    concept: patterns for concept, patterns in V2_CONCEPT_PATTERNS.items()
    if concept not in {"laceration", "weakness", "dysuria"}
}
CONCEPT_PATTERNS.update(
    {
        "limb_pain": (
            r"\b(?:arm|leg|limb)\s+pain\b",
            r"\b(?:pain|ache)\s+in\s+(?:my\s+)?(?:arm|leg|limb)s?\b",
        ),
        "rash_skin": (
            r"\brash(?:es)?\b",
            r"\bhives\b",
            r"\bskin\s+irritation\b",
        ),
        "urinary_symptoms": (
            r"\burinary\s+(?:symptoms?|frequency|urgency|retention|tract\s+infection)\b",
            r"\b(?:dysuria|painful\s+urination|hematuria|uti)\b",
            r"\bfrequent\s+urination\b",
        ),
        "wound_laceration": (
            r"\blacerations?\b",
            r"\blacerated\b",
            r"\bwounds?\b",
            r"\bcuts?\b",
        ),
        "weakness_fatigue": (
            r"\bweakness\b",
            r"\bweak\b",
            r"\bfatigue\b",
            r"\btired(?:ness)?\b",
        ),
        "vomiting_diarrhea": (
            r"\bvomiting\s+(?:and\s+)?diarrhea\b",
            r"\bnausea\s+vomiting\s+diarrhea\b",
        ),
        "bleeding_anemia": (
            r"\bbleeding\b",
            r"\banemia\b",
            r"\bblood\s+loss\b",
        ),
        "back_pain": (
            r"\bback\s+pain\b",
            r"\blower\s+back\s+pain\b",
            r"\bbackache\b",
        ),
        "stroke": (r"\bstroke\b",),
        "hypertension": (r"\bhypertension\b",),
        "diabetes": (r"\bdiabetes\b",),
    }
)

CONCEPT_CATEGORIES: dict[str, tuple[str, ...]] = {
    concept: categories
    for concept, categories in V2_CONCEPT_CATEGORIES.items()
    if concept not in {"laceration", "weakness", "dysuria"}
}
CONCEPT_CATEGORIES.update(
    {
        "limb_pain": ("MSK",),
        "rash_skin": ("OTHER",),
        "urinary_symptoms": ("GU_RENAL",),
        "wound_laceration": ("INJURY",),
        "weakness_fatigue": ("NEURO",),
        "vomiting_diarrhea": ("GI_ABDOMINAL",),
        "bleeding_anemia": ("GI_ABDOMINAL", "METABOLIC_ENDO_HEME"),
        "back_pain": ("MSK",),
        "stroke": ("NEURO",),
        "hypertension": ("CARDIAC_CIRC",),
        "diabetes": ("METABOLIC_ENDO_HEME",),
    }
)

ABBREVIATION_PATTERNS = (
    (re.compile(r"(?<!\w)n\s*/\s*v\s*/\s*d(?!\w)", re.IGNORECASE), "vomiting diarrhea"),
    (re.compile(r"(?<!\w)s\s*/\s*p(?!\w)", re.IGNORECASE), "status post"),
    (re.compile(r"(?<!\w)f\s*/\s*u(?!\w)", re.IGNORECASE), "follow up"),
    (re.compile(r"(?<!\w)n\s*/\s*v(?!\w)", re.IGNORECASE), "vomiting"),
    (re.compile(r"(?<!\w)h\s*/\s*a(?!\w)", re.IGNORECASE), "headache"),
    (re.compile(r"\babd\b", re.IGNORECASE), "abdominal"),
    (re.compile(r"\bsob\b", re.IGNORECASE), "shortness of breath"),
    (re.compile(r"\bcp\b", re.IGNORECASE), "chest pain"),
    (re.compile(r"\blbp\b", re.IGNORECASE), "lower back pain"),
    (re.compile(r"\betoh\b", re.IGNORECASE), "alcohol"),
    (re.compile(r"\bsi\b", re.IGNORECASE), "suicidal ideation"),
    (re.compile(r"\bams\b", re.IGNORECASE), "altered mental status"),
    (re.compile(r"\buti\b", re.IGNORECASE), "urinary symptoms"),
    (re.compile(r"\bcva\b", re.IGNORECASE), "stroke"),
    (re.compile(r"\bhtn\b", re.IGNORECASE), "hypertension"),
    (re.compile(r"\bdm\b", re.IGNORECASE), "diabetes"),
)

NEGATION_PATTERNS = (
    re.compile(r"\bno\b"),
    re.compile(r"\bden(?:y|ies|ied)\b"),
    re.compile(r"\bwithout\b"),
    re.compile(r"\br\s*/\s*o\b"),
    re.compile(r"\brule\s+out\b"),
)
UNCERTAINTY_PATTERNS = (
    re.compile(r"\bpossible\b"),
    re.compile(r"\bpossibly\b"),
    re.compile(r"\bmaybe\b"),
    re.compile(r"\bquestion(?:able)?\b"),
)


def normalize_abbreviations(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.lower()).strip()
    for pattern, replacement in ABBREVIATION_PATTERNS:
        normalized = pattern.sub(replacement, normalized)
    return normalized


def _polarity(text: str, start: int, end: int) -> str:
    prefix = text[max(0, start - 60) : start]
    window = prefix.split()[-6:]
    local_prefix = " ".join(window)
    if any(pattern.search(local_prefix) for pattern in NEGATION_PATTERNS):
        return "NEGATED"
    if any(pattern.search(local_prefix) for pattern in UNCERTAINTY_PATTERNS):
        return "UNCERTAIN"
    if "?" in prefix[-12:] or "?" in text[end : min(len(text), end + 4)]:
        return "UNCERTAIN"
    return "PRESENT"


def _parse_patterns(
    normalized: str,
    patterns_by_concept: dict[str, tuple[str, ...]],
    *,
    recheck: bool = False,
) -> list[tuple[str, int, int, str]]:
    matches: list[tuple[str, int, int, str]] = []
    for concept, patterns in patterns_by_concept.items():
        for pattern in patterns:
            for match in re.finditer(pattern, normalized):
                polarity = _polarity(normalized, match.start(), match.end())
                if recheck and polarity == "PRESENT" and "?" in normalized[: match.start()]:
                    polarity = "UNCERTAIN"
                matches.append((concept, match.start(), match.end(), polarity))
    matches.sort(key=lambda item: (item[1], -(item[2] - item[1]), item[0]))
    selected: list[tuple[str, int, int, str]] = []
    for candidate in matches:
        if any(
            candidate[1] < current[2] and current[1] < candidate[2]
            for current in selected
        ):
            continue
        selected.append(candidate)
    return selected


def parse_text(text: str, *, recheck: bool = False) -> list[tuple[str, int, int, str]]:
    return _parse_patterns(
        normalize_abbreviations(text),
        CONCEPT_PATTERNS,
        recheck=recheck,
    )


def parse_text_v2(text: str) -> list[tuple[str, int, int, str]]:
    return _parse_patterns(text.lower(), V2_CONCEPT_PATTERNS)


def run(context: EncounterContext, *, recheck: bool = False) -> NodeOutput:
    if not context.triage_rows:
        return NodeOutput("text", "NO_FINDINGS", [], ["chief complaint missing"])
    row = context.triage_rows[0]
    complaint = row["values"].get("chiefcomplaint")
    if not isinstance(complaint, str) or not complaint.strip():
        return NodeOutput("text", "NO_FINDINGS", [], ["chief complaint missing"])
    findings = [
        make_evidence(
            "triage",
            row["source_id"],
            row["time"],
            "complaint_concept",
            concept,
            None,
            polarity,
            start,
            end,
        )
        for concept, start, end, polarity in parse_text(complaint, recheck=recheck)
    ]
    notes = []
    if any(item.flag == "NEGATED" for item in findings):
        notes.append("negated concepts present; they are not positive support")
    if any(item.flag == "UNCERTAIN" for item in findings):
        notes.append("uncertain concepts present")
    if not findings:
        notes.append("no lexicon concepts found")
    return NodeOutput("text", "OK" if findings else "NO_FINDINGS", findings, notes)
