"""Deterministic ICD-to-model-category rules shared by offline and runtime paths."""

from __future__ import annotations

import hashlib


CATEGORIES = (
    "NEURO",
    "CARDIAC_CIRC",
    "RESPIRATORY",
    "GI_ABDOMINAL",
    "INFECTION_FEVER",
    "GU_RENAL",
    "MSK",
    "INJURY",
    "PSYCH_SUBSTANCE",
    "METABOLIC_ENDO_HEME",
    "OTHER",
)
RULE_VERSION = "icd-category-rules-v1"


def category_case(code_expr: str, version_expr: str) -> str:
    code = (
        f"regexp_replace(upper(trim(cast({code_expr} AS VARCHAR))), "
        "'[^A-Z0-9]', '', 'g')"
    )
    version = f"try_cast({version_expr} AS INTEGER)"
    number = f"try_cast(left(regexp_extract({code}, '^([0-9]+)', 1), 3) AS INTEGER)"
    i_block = (
        f"({code} LIKE 'I%' AND "
        f"try_cast(substr({code}, 2, 2) AS INTEGER) BETWEEN 60 AND 69)"
    )
    return f"""
        CASE
            WHEN {version} = 10 AND (
                {code} LIKE 'G%' OR {i_block} OR
                {code} LIKE 'R51%' OR {code} LIKE 'R42%' OR
                {code} LIKE 'R41%' OR {code} LIKE 'R55%' OR {code} LIKE 'R56%'
            ) THEN 'NEURO'
            WHEN {version} = 9 AND (
                {number} BETWEEN 320 AND 359 OR
                {number} BETWEEN 430 AND 438 OR
                {code} LIKE '7800%' OR {code} LIKE '7802%' OR
                {code} LIKE '7803%' OR {code} LIKE '7804%' OR
                {code} LIKE '78097%' OR {code} LIKE '7840%'
            ) THEN 'NEURO'
            WHEN {version} = 10 AND (
                ({code} LIKE 'I%' AND NOT {i_block}) OR
                {code} LIKE 'R07%' OR {code} LIKE 'R00%'
            ) THEN 'CARDIAC_CIRC'
            WHEN {version} = 9 AND (
                {number} BETWEEN 390 AND 459 OR
                {code} LIKE '7865%' OR {code} LIKE '7851%'
            ) THEN 'CARDIAC_CIRC'
            WHEN {version} = 10 AND (
                {code} LIKE 'J%' OR {code} LIKE 'R05%' OR {code} LIKE 'R06%'
            ) THEN 'RESPIRATORY'
            WHEN {version} = 9 AND (
                {number} BETWEEN 460 AND 519 OR
                substr({code}, 1, 4) BETWEEN '7860' AND '7864'
            ) THEN 'RESPIRATORY'
            WHEN {version} = 10 AND (
                {code} LIKE 'K%' OR {code} LIKE 'R10%' OR
                {code} LIKE 'R11%' OR {code} LIKE 'R12%' OR
                {code} LIKE 'R19%'
            ) THEN 'GI_ABDOMINAL'
            WHEN {version} = 9 AND (
                {number} BETWEEN 520 AND 579 OR
                {code} LIKE '787%' OR {code} LIKE '789%'
            ) THEN 'GI_ABDOMINAL'
            WHEN {version} = 10 AND (
                {code} LIKE 'A%' OR {code} LIKE 'B%' OR {code} LIKE 'R50%'
                OR substr({code}, 1, 3) BETWEEN 'L00' AND 'L08'
            ) THEN 'INFECTION_FEVER'
            WHEN {version} = 9 AND (
                {number} BETWEEN 1 AND 139 OR {code} LIKE '7806%' OR
                {number} BETWEEN 680 AND 686
            ) THEN 'INFECTION_FEVER'
            WHEN {version} = 10 AND (
                {code} LIKE 'N%' OR
                substr({code}, 1, 3) BETWEEN 'R30' AND 'R39'
            ) THEN 'GU_RENAL'
            WHEN {version} = 9 AND (
                {number} BETWEEN 580 AND 629 OR {code} LIKE '788%'
            ) THEN 'GU_RENAL'
            WHEN {version} = 10 AND {code} LIKE 'M%' THEN 'MSK'
            WHEN {version} = 9 AND {number} BETWEEN 710 AND 739 THEN 'MSK'
            WHEN {version} = 10 AND {code} LIKE 'T%' AND
                substr({code}, 1, 3) BETWEEN 'T80' AND 'T88'
                THEN 'OTHER'
            WHEN {version} = 9 AND {number} BETWEEN 996 AND 999
                THEN 'OTHER'
            WHEN {version} = 10 AND (
                {code} LIKE 'S%' OR
                ({code} LIKE 'T%' AND
                 NOT (substr({code}, 1, 3) BETWEEN 'T80' AND 'T88')) OR
                substr({code}, 1, 1) BETWEEN 'V' AND 'Y'
            ) THEN 'INJURY'
            WHEN {version} = 9 AND (
                {number} BETWEEN 800 AND 995 OR {code} LIKE 'E%'
            ) THEN 'INJURY'
            WHEN {version} = 10 AND {code} LIKE 'F%' THEN 'PSYCH_SUBSTANCE'
            WHEN {version} = 9 AND {number} BETWEEN 290 AND 319
                THEN 'PSYCH_SUBSTANCE'
            WHEN {version} = 10 AND (
                {code} LIKE 'E%' OR {code} LIKE 'D%'
            ) THEN 'METABOLIC_ENDO_HEME'
            WHEN {version} = 9 AND {number} BETWEEN 240 AND 289
                THEN 'METABOLIC_ENDO_HEME'
            ELSE 'OTHER'
        END
    """


def rule_checksum() -> str:
    return hashlib.sha256(
        category_case("icd_code", "icd_version").encode("utf-8")
    ).hexdigest()
