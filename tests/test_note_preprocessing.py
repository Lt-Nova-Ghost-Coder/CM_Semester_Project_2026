import pandas as pd

from src.note_preprocessing import filter_and_separate_notes


def _notes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "note_id": ["1", "2", "3", "4"],
            "subject_id": ["10", "10", "11", None],
            "hadm_id": ["100", "100", "101", "102"],
            "note_type": ["DS", "AD", "RR", "DS"],
            "charttime": pd.to_datetime(
                ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]
            ),
            "text": ["main", "addendum", "report", "invalid"],
        }
    )


def test_filters_missing_required_field_and_separates_addenda():
    main, addenda, dropped = filter_and_separate_notes(_notes())

    assert main["note_id"].tolist() == ["1", "3"]
    assert addenda["note_id"].tolist() == ["2"]
    assert dropped == {
        "subject_id": 1,
        "hadm_id": 0,
        "note_id": 0,
        "charttime": 0,
        "text": 0,
    }


def test_filters_are_sequential_and_count_each_dropped_row_once():
    notes = _notes()
    notes.loc[0, "hadm_id"] = None
    notes.loc[1, "note_id"] = None
    notes.loc[2, "text"] = None

    _, _, dropped = filter_and_separate_notes(notes)

    assert dropped == {
        "subject_id": 1,
        "hadm_id": 1,
        "note_id": 1,
        "charttime": 0,
        "text": 1,
    }
