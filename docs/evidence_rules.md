# Evidence rules

The fixed coordinator uses these rules to create cited support, opposition, and
missing-input claims. They are screening associations, not diagnoses or treatment
recommendations. A normal observation is weak counter-evidence only where stated;
it never rules a condition out. Negated and uncertain complaint concepts are never
positive support.

| Category | Supports | Opposes / weak counter-evidence | Missing inputs |
| --- | --- | --- | --- |
| NEURO | Headache, dizziness, syncope, seizure, weakness, altered mental status; prior neurological diagnosis | No normal vital sign is an exclusion | Neurologic examination, imaging, and labs are not loaded |
| CARDIAC_CIRC | Chest pain, palpitations, syncope; high/low heart rate; shock index >0.9 | No normal vital sign is an exclusion | ECG, cardiac biomarkers, and labs are not loaded |
| RESPIRATORY | Low SpO2, respiratory rate >20, dyspnea/cough; prior respiratory diagnosis; asthma/COPD inhaler class | Normal SpO2 and respiratory rate are weak counter-evidence | Chest imaging and labs are not loaded |
| GI_ABDOMINAL | Abdominal pain, vomiting, nausea, diarrhea; prior GI diagnosis | Normal observations do not exclude abdominal disease | Abdominal examination, imaging, and labs are not loaded |
| INFECTION_FEVER | Fever complaint, temperature >100.4 F; prior infection diagnosis | Normal temperature weakly opposes fever, not infection | Labs and cultures are unavailable |
| GU_RENAL | Dysuria; prior GU/renal diagnosis | No normal vital sign is an exclusion | Urinalysis and renal labs are unavailable |
| MSK | Back-pain complaint; prior MSK diagnosis | No normal vital sign is an exclusion | Musculoskeletal examination and imaging are not loaded |
| INJURY | Injury, fall, or laceration complaint; prior injury diagnosis | No complaint is not counter-evidence | Injury examination and imaging are not loaded |
| PSYCH_SUBSTANCE | Alcohol, depression, or suicidal-ideation complaint; prior diagnosis | No complaint is not counter-evidence | Behavioral-health assessment is not loaded |
| METABOLIC_ENDO_HEME | Prior metabolic/endocrine/hematologic diagnosis; diabetes medication class | Normal vital signs do not exclude metabolic disease | Labs are unavailable |
| OTHER | Prior diagnosis mapped to OTHER | No normal observation excludes this broad category | Diagnostic work-up is unavailable |

Every claim references one or more evidence IDs. Availability markers are explicit
`MISSING` evidence, never normal findings. Triage observations are timestamped at
`intime`; vitals are restricted to `intime <= charttime <= cutoff_time`; history
evidence must be strictly earlier than `intime`. The verifier rejects unsupported
claims and never changes model-candidate order.

## Cross-source and confidence checks

The coordinator compares cleaned triage observations with in-window vitals for
temperature (`temp_f`), heart rate (`hr`), respiratory rate (`rr`), oxygen
saturation (`spo2`), and systolic blood pressure (`sbp`). Diastolic BP is excluded
because it has no screening abnormality flag. If either side is missing, invalid,
or lacks a finite cleaned value, the pair is skipped and counted as
`not_comparable` for that field; it is never called a conflict.

A pair with different screening flags is `change_over_time` if its absolute
numeric change does not exceed the field's limit, and `implausible_discordance`
otherwise. Limits per 30 minutes are 3 °F for temperature, 60 bpm for heart rate,
20 breaths/min for respiratory rate, 15 percentage points for SpO2, and 60 mmHg
for systolic BP. Limits scale linearly with elapsed time, using a one-minute
minimum interval. The latest discordant in-window observation is cited with its
triage counterpart. A `change_over_time` claim is kept as a note labelled
"may reflect clinical change or treatment; not an inconsistency"; only
`implausible_discordance` is downgraded.

A PRESENT fever complaint with a NORMAL valid temperature creates a separate
`complaint_objective_mismatch` note. It is not a downgrade. Verification reports
`LOW_CONFIDENCE` when the top model score is below 0.35 or its margin over second
place is below 0.05. Otherwise, missing sources add the caveat codes
`NO_VITALS_IN_WINDOW`, `NO_LABS`, and/or `NO_COMPLAINT_CONCEPTS`; absent caveats
yield `VERIFIED`. The labs stub adds `NO_LABS` but does not itself force
`LOW_CONFIDENCE`.

## Complaint lexicon V3

The rule-based parser lowercases and normalizes common abbreviations before
matching: `abd` to abdominal, `sob` to shortness of breath, `cp` to chest pain,
`n/v` and `n/v/d` to vomiting (and diarrhea), `h/a` to headache, `lbp` to lower
back pain, `etoh` to alcohol, `si` to suicidal ideation, `f/u` to follow up,
`s/p` to status post, `ams` to altered mental status, `uti` to urinary symptoms,
`cva` to stroke, `htn` to hypertension, and `dm` to diabetes.

V3 separates limb pain from back pain, skin rash, urinary symptoms,
wound/laceration, falls, weakness/fatigue, vomiting/diarrhea, and
bleeding/anemia. Arm and leg pain map to `limb_pain`; `back_pain` matches back
pain only. Negated and uncertain matches remain non-supporting concepts.

Coverage is compared with the V2 parser on FULL train+val and DEMO complaints;
TEST complaints are excluded. Uncovered FULL train+val complaint tokens are
ranked by corpus frequency, not model importance. The aggregate unigram/bigram
counts in `outputs/uncovered_tokens.md` contain no complaint rows or free text.
