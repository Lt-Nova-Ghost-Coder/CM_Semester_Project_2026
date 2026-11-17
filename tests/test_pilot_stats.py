import pandas as pd

from scripts.pilot_stats import build_pilot_stats


def _frame(note_ids, note_types, subject_ids, hadm_ids):
    row_count = len(note_ids)
    return pd.DataFrame(
        {
            "note_id": note_ids,
            "subject_id": subject_ids,
            "hadm_id": hadm_ids,
            "note_type": note_types,
            "note_seq": range(row_count),
            "charttime": pd.to_datetime(["2020-01-01"] * row_count),
            "storetime": pd.to_datetime(["2020-01-02"] * row_count),
            "text": ["x" * (index + 1) for index in range(row_count)],
        }
    )


def test_admission_grouping_uses_shared_subject_and_hadm(monkeypatch, tmp_path):
    discharge = _frame(["d1", "d2", "d3"], ["DS"] * 3, ["1", "1", "2"], ["10", "11", "20"])
    radiology = _frame(
        ["r1", "r2", "r3", "r4"],
        ["RR"] * 4,
        ["1", "1", "1", "3"],
        ["10", "10", "11", "30"],
    )
    frames = {"discharge": discharge, "radiology": radiology}

    def fake_iter_note_chunks(path, chunksize):
        yield frames[path.name.split(".")[0]]

    monkeypatch.setattr("scripts.pilot_stats.iter_note_chunks", fake_iter_note_chunks)
    paths = {
        "discharge": tmp_path / "discharge.csv.gz",
        "radiology": tmp_path / "radiology.csv.gz",
    }
    stats = build_pilot_stats(paths, chunksize=2)

    assert stats["admissions_with_discharge_and_radiology"] == 2
    assert stats["radiology_reports_per_qualifying_admission"] == {
        "min": 1,
        "median": 1.5,
        "max": 2,
    }
