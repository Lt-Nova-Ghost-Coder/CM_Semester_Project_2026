"""Required-field filtering and addendum separation for note rows."""

import pandas as pd

REQUIRED_FIELDS = ("subject_id", "hadm_id", "note_id", "charttime", "text")
ADDENDUM_TYPES = ("AD", "AR")


def filter_and_separate_notes(
    notes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Drop rows missing required fields, then split addenda from main notes."""
    filtered = notes.copy()
    dropped_by_filter: dict[str, int] = {}

    for column in REQUIRED_FIELDS:
        missing = filtered[column].isna()
        dropped_by_filter[column] = int(missing.sum())
        filtered = filtered.loc[~missing].copy()

    is_addendum = filtered["note_type"].isin(ADDENDUM_TYPES)
    main_notes = filtered.loc[~is_addendum].copy()
    addenda = filtered.loc[is_addendum].copy()
    return main_notes, addenda, dropped_by_filter
