"""Load MIMIC-IV-Note CSV files without exposing note text in diagnostics."""

from collections.abc import Iterator
from pathlib import Path

import pandas as pd

NOTE_COLUMNS = (
    "note_id",
    "subject_id",
    "hadm_id",
    "note_type",
    "note_seq",
    "charttime",
    "storetime",
    "text",
)
IDENTIFIER_DTYPES = {
    "note_id": "string",
    "subject_id": "string",
    "hadm_id": "string",
    "note_type": "string",
}
DEFAULT_CHUNK_SIZE = 100_000


def iter_note_chunks(
    path: str | Path, chunksize: int = DEFAULT_CHUNK_SIZE
) -> Iterator[pd.DataFrame]:
    """Yield parsed chunks containing only the supported note columns."""
    for chunk in pd.read_csv(
        path,
        usecols=list(NOTE_COLUMNS),
        dtype=IDENTIFIER_DTYPES,
        chunksize=chunksize,
    ):
        for column in ("charttime", "storetime"):
            chunk[column] = pd.to_datetime(chunk[column], errors="coerce")
        yield chunk


def load_note_file(path: str | Path) -> pd.DataFrame:
    """Load a note file into one DataFrame when the caller can hold it in memory."""
    chunks = list(iter_note_chunks(path))
    if not chunks:
        return pd.DataFrame(columns=NOTE_COLUMNS)
    return pd.concat(chunks, ignore_index=True)


def load_note_data(data_dir: str | Path = "data/raw") -> dict[str, pd.DataFrame]:
    """Load the discharge and radiology files from a MIMIC-IV-Note raw directory."""
    raw_dir = Path(data_dir)
    return {
        "discharge": load_note_file(raw_dir / "discharge.csv.gz"),
        "radiology": load_note_file(raw_dir / "radiology.csv.gz"),
    }
