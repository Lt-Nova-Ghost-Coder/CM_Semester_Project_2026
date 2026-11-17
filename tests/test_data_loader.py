import pandas as pd

from src.data_loader import NOTE_COLUMNS, iter_note_chunks


def test_loader_selects_configured_columns_and_parses_timestamps(tmp_path):
    source = pd.DataFrame(
        {
            "note_id": ["n1"],
            "subject_id": ["s1"],
            "hadm_id": ["a1"],
            "note_type": ["RR"],
            "note_seq": [1],
            "charttime": ["2020-01-01 12:00:00"],
            "storetime": ["2020-01-01 12:30:00"],
            "text": ["synthetic note"],
            "unused_column": ["not loaded"],
        }
    )
    path = tmp_path / "synthetic.csv.gz"
    source.to_csv(path, index=False, compression="gzip")

    chunks = list(iter_note_chunks(path, chunksize=1))

    assert len(chunks) == 1
    assert chunks[0].columns.tolist() == list(NOTE_COLUMNS)
    assert pd.api.types.is_datetime64_any_dtype(chunks[0]["charttime"])
    assert pd.api.types.is_datetime64_any_dtype(chunks[0]["storetime"])
