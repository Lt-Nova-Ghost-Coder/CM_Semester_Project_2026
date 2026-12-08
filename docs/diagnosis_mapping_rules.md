# Primary diagnosis category mapping rules

The mapping is applied in the listed order; the first matching rule wins. ICD
codes are normalized to uppercase alphanumeric characters before matching.
ICD-9 numeric ranges use the first three digits because MIMIC codes commonly
omit the decimal point. ICD-10 chapters are recognized from the code prefixes
listed below. Codes not matched by a rule map to `OTHER`.

1. **NEURO**
   - ICD-10: `G*`, `I60`-`I69`, `R51*` (headache), `R42` (dizziness),
     `R41*` (altered mental status), `R55` (syncope), `R56*` (convulsions).
   - ICD-9: `320`-`359`, `430`-`438`, `780.0x`, `780.2`, `780.3`, `780.4`,
     `780.97`, `784.0`.
2. **CARDIAC_CIRC**
   - ICD-10: remaining `I*` codes, `R07*` (chest pain), `R00*` (palpitations).
   - ICD-9: `390`-`459`, `786.5x` (chest pain), `785.1`.
3. **RESPIRATORY**
   - ICD-10: `J*`, `R05*`, `R06*`.
   - ICD-9: `460`-`519`, `786.0`-`786.4`.
4. **GI_ABDOMINAL**
   - ICD-10: `K*`, `R10*`, `R11*`, `R12*`, `R19*`.
   - ICD-9: `520`-`579`, `787.x`, `789.x`.
5. **INFECTION_FEVER**
   - ICD-10: `A*`, `B*`, `R50*`, skin/soft-tissue infection codes `L00`-`L08`.
   - ICD-9: `001`-`139`, `780.6x`, skin/soft-tissue infection codes `680`-`686`.
   - Organ-specific diagnoses (for example pneumonia or urinary infection)
     remain in their organ-system category.
6. **GU_RENAL**
   - ICD-10: `N*`, `R30`-`R39`.
   - ICD-9: `580`-`629`, `788.x`.
7. **MSK**
   - ICD-10: `M*`.
   - ICD-9: `710`-`739`.
8. **INJURY**
   - ICD-10: `S*`, `T*` except complications-of-care `T80`-`T88`, and
     external-cause `V*`-`Y*`.
   - ICD-9: `800`-`995`, `E` codes; `996`-`999` complications of care are
     excluded and map to `OTHER`.
9. **PSYCH_SUBSTANCE**
   - ICD-10: `F*`.
   - ICD-9: `290`-`319`.
10. **METABOLIC_ENDO_HEME**
    - ICD-10: `E*`, `D*`.
    - ICD-9: `240`-`289`.
11. **OTHER**
    - Every unmatched code, including skin, eye/ear, pregnancy, neoplasm,
      non-infectious skin conditions, ICD-9 `V` codes, ICD-10 `Z` codes,
      ICD-9 complications-of-care `996`-`999`, ICD-10 complications-of-care
      `T80`-`T88`, and unspecified `R` symptoms such as weakness or fatigue.

Specific symptom rules take precedence over broader chapters. Thus `R07*`
chest pain is `CARDIAC_CIRC`, `R06*` dyspnea is `RESPIRATORY`, `R10*` abdominal
pain is `GI_ABDOMINAL`, and only the listed neurological `R` codes are `NEURO`.
For ICD-9, the more specific `780.x` and `786.x` symptom rules are applied
before any broader numeric chapter rule; ICD-9 `780` codes not explicitly
listed above map to `OTHER`.
The explicit complications-of-care exclusions (`996`-`999` and `T80`-`T88`)
take precedence over the broader injury ranges.
