"""Cutoff-enforced loading of one or more processed ED encounters."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import duckdb
import pandas as pd

from .artifacts import mapping_provenance, processed_dir_for
from .icd_classification import category_case


TABLES = (
    "cohort",
    "features",
    "triage",
    "vitalsign",
    "admissions",
    "diagnoses_icd",
    "edstays",
    "medrecon",
)


def _sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _timestamp(value: Any) -> datetime:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("Encounter timestamp is missing.")
    return stamp.to_pydatetime()


def _iso(value: Any) -> str:
    return _timestamp(value).isoformat()


def enforce_cutoff(
    rows: list[dict[str, Any]],
    intime: datetime,
    cutoff_time: datetime,
) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if intime <= _timestamp(row["time"]) <= cutoff_time
    ]


def keep_strictly_prior(
    rows: list[dict[str, Any]],
    intime: datetime,
) -> list[dict[str, Any]]:
    return [row for row in rows if _timestamp(row["time"]) < intime]


@dataclass
class EncounterContext:
    stay_id: int
    subject_id: int
    split: str
    intime: datetime
    cutoff_time: datetime
    features: dict[str, Any]
    triage_rows: list[dict[str, Any]]
    vitals_rows: list[dict[str, Any]]
    prior_admissions: list[dict[str, Any]]
    prior_ed_stays: list[dict[str, Any]]
    prior_diagnoses: list[dict[str, Any]]
    prior_meds: list[dict[str, Any]]
    source_rows: dict[tuple[str, str], dict[str, Any]]
    data_sources: list[str] = field(default_factory=list)
    outtime: datetime | None = None


class EncounterReader:
    def __init__(self, data_dir: str = "demo") -> None:
        if data_dir not in {"demo", "full"}:
            raise ValueError("data_dir must be demo or full.")
        self.data_dir = data_dir
        self.processed_dir = processed_dir_for(data_dir)
        missing = [
            f"{table}.parquet"
            for table in TABLES
            if not (self.processed_dir / f"{table}.parquet").is_file()
        ]
        if missing:
            raise FileNotFoundError("Missing processed inputs: " + ", ".join(missing))
        if (
            (self.processed_dir / "home_med_class_mapping.json").is_file()
            or (self.processed_dir / "diagnosis_rules.json").is_file()
        ):
            mapping_provenance(self.processed_dir)
        self.connection = duckdb.connect(database=":memory:")
        for table in TABLES:
            path = self.processed_dir / f"{table}.parquet"
            if (
                table == "features"
                and (self.processed_dir / "features_s4.parquet").is_file()
            ):
                path = self.processed_dir / "features_s4.parquet"
            self.connection.execute(
                f"CREATE TEMP VIEW {table} AS "
                f"SELECT * FROM read_parquet({_sql_string(str(path))})"
            )
        self.med_mapping_path = self.processed_dir / "home_med_class_mapping.csv"

    def close(self) -> None:
        self.connection.close()

    def load_many(self, stay_ids: list[int]) -> list[EncounterContext]:
        normalized_ids = [int(value) for value in stay_ids]
        if not normalized_ids or any(value <= 0 for value in normalized_ids):
            raise ValueError("At least one positive stay_id is required.")
        if len(set(normalized_ids)) != len(normalized_ids):
            raise ValueError("stay_ids must be unique.")
        self.connection.register(
            "requested_stays", pd.DataFrame({"stay_id": normalized_ids})
        )
        cohort_features = self._fetch(
            """
            SELECT c.stay_id, c.subject_id, c.split, c.intime, c.outtime, c.cutoff_time,
                f.* EXCLUDE (stay_id)
            FROM cohort c
            JOIN requested_stays r USING (stay_id)
            JOIN features f USING (stay_id)
            ORDER BY c.stay_id
            """
        )
        if len(cohort_features) != len(normalized_ids):
            raise KeyError("Each requested stay_id must identify one cohort/features row.")
        if cohort_features["stay_id"].nunique() != len(normalized_ids):
            raise ValueError("A requested stay_id has duplicate cohort/features rows.")
        triage = self._fetch(
            """
            SELECT t.*
            FROM triage t
            JOIN requested_stays r USING (stay_id)
            ORDER BY t.stay_id, t.subject_id, t.temperature, t.heartrate,
                t.resprate, t.o2sat, t.sbp, t.dbp, t.pain, t.acuity,
                t.chiefcomplaint
            """
        )
        vitals = self._fetch(
            """
            SELECT v.*
            FROM vitalsign v
            JOIN cohort c USING (stay_id)
            JOIN requested_stays r USING (stay_id)
            WHERE v.charttime >= c.intime AND v.charttime <= c.cutoff_time
            ORDER BY v.stay_id, v.charttime, v.temperature, v.heartrate,
                v.resprate, v.o2sat, v.sbp, v.dbp, v.rhythm, v.pain
            """
        )
        prior_admissions = self._fetch(
            """
            SELECT c.stay_id AS current_stay_id,
                a.subject_id, a.hadm_id, a.dischtime
            FROM cohort c
            JOIN requested_stays r USING (stay_id)
            JOIN admissions a ON a.subject_id = c.subject_id
            WHERE a.dischtime < c.intime
            ORDER BY c.stay_id, a.dischtime, a.hadm_id
            """
        )
        prior_ed_stays = self._fetch(
            """
            SELECT c.stay_id AS current_stay_id,
                e.subject_id, e.stay_id AS prior_stay_id, e.outtime
            FROM cohort c
            JOIN requested_stays r USING (stay_id)
            JOIN edstays e ON e.subject_id = c.subject_id
            WHERE e.stay_id <> c.stay_id AND e.outtime < c.intime
            ORDER BY c.stay_id, e.outtime, e.stay_id
            """
        )
        historical_category = category_case("d.icd_code", "d.icd_version")
        prior_diagnoses = self._fetch(
            f"""
            SELECT c.stay_id AS current_stay_id, a.hadm_id, a.dischtime,
                d.seq_num, {historical_category} AS category
            FROM cohort c
            JOIN requested_stays r USING (stay_id)
            JOIN admissions a ON a.subject_id = c.subject_id
                AND a.dischtime < c.intime
            JOIN diagnoses_icd d ON d.hadm_id = a.hadm_id
            ORDER BY c.stay_id, a.dischtime, a.hadm_id, d.seq_num
            """
        )
        if self.med_mapping_path.is_file():
            mapping_path = _sql_string(str(self.med_mapping_path))
            prior_meds = self._fetch(
                f"""
                SELECT c.stay_id AS current_stay_id,
                    e.stay_id AS prior_stay_id, m.charttime,
                    m.etc_rn, m.etcdescription,
                    map.feature_column
                FROM cohort c
                JOIN requested_stays r USING (stay_id)
                JOIN edstays e ON e.subject_id = c.subject_id
                    AND e.stay_id <> c.stay_id AND e.outtime < c.intime
                JOIN medrecon m ON m.stay_id = e.stay_id
                    AND m.charttime < c.intime
                JOIN read_csv_auto({mapping_path}, header = true) map
                    ON map.etcdescription = m.etcdescription
                ORDER BY c.stay_id, m.charttime, e.stay_id, m.etc_rn
                """
            )
        else:
            prior_meds = pd.DataFrame()
        return self._build_contexts(
            normalized_ids,
            cohort_features,
            triage,
            vitals,
            prior_admissions,
            prior_ed_stays,
            prior_diagnoses,
            prior_meds,
        )

    def _fetch(self, query: str) -> pd.DataFrame:
        return self.connection.execute(query).fetchdf()

    def _build_contexts(
        self,
        stay_ids: list[int],
        cohort_features: pd.DataFrame,
        triage: pd.DataFrame,
        vitals: pd.DataFrame,
        prior_admissions: pd.DataFrame,
        prior_ed_stays: pd.DataFrame,
        prior_diagnoses: pd.DataFrame,
        prior_meds: pd.DataFrame,
    ) -> list[EncounterContext]:
        result: list[EncounterContext] = []
        for row in cohort_features.to_dict("records"):
            stay_id = int(row["stay_id"])
            subject_id = int(row["subject_id"])
            intime = _timestamp(row["intime"])
            cutoff_time = _timestamp(row["cutoff_time"])
            if cutoff_time < intime:
                raise ValueError("cutoff_time precedes intime.")
            feature_values = {
                key: value
                for key, value in row.items()
                if key not in {
                    "stay_id",
                    "subject_id",
                    "split",
                    "intime",
                    "outtime",
                    "cutoff_time",
                }
            }
            triage_group = triage[triage["stay_id"] == stay_id].copy()
            triage_rows = self._row_records(
                triage_group,
                "triage",
                stay_id,
                time_column=None,
                default_time=intime,
            )
            if any(
                row["subject_id"] != subject_id
                for row in triage_rows
            ):
                raise ValueError("Triage subject_id does not match cohort.")
            vitals_group = vitals[vitals["stay_id"] == stay_id].copy()
            vitals_rows = self._row_records(
                vitals_group,
                "vitalsign",
                stay_id,
                time_column="charttime",
            )
            vitals_rows = enforce_cutoff(vitals_rows, intime, cutoff_time)
            if any(
                row["subject_id"] != subject_id
                for row in vitals_rows
            ):
                raise ValueError("Vitalsign subject_id does not match cohort.")
            admission_rows = self._history_records(
                prior_admissions,
                stay_id,
                id_column="hadm_id",
                time_column="dischtime",
                table="admissions",
                output_id_name="hadm_id",
            )
            ed_rows = self._history_records(
                prior_ed_stays,
                stay_id,
                id_column="prior_stay_id",
                time_column="outtime",
                table="edstays",
                output_id_name="prior_stay_id",
            )
            diagnosis_rows = self._history_records(
                prior_diagnoses,
                stay_id,
                id_column="hadm_id",
                time_column="dischtime",
                table="diagnoses_icd",
                output_id_name="hadm_id",
            )
            med_rows = self._medication_records(prior_meds, stay_id)
            admission_rows = keep_strictly_prior(admission_rows, intime)
            ed_rows = keep_strictly_prior(ed_rows, intime)
            diagnosis_rows = keep_strictly_prior(diagnosis_rows, intime)
            med_rows = keep_strictly_prior(med_rows, intime)
            source_rows: dict[tuple[str, str], dict[str, Any]] = {}
            for collection in (triage_rows, vitals_rows, admission_rows, ed_rows,
                               diagnosis_rows, med_rows):
                for source in collection:
                    source_rows[(source["source_table"], source["source_id"])] = source
            result.append(
                EncounterContext(
                    stay_id=stay_id,
                    subject_id=subject_id,
                    split=str(row["split"]),
                    intime=intime,
                    cutoff_time=cutoff_time,
                    outtime=_timestamp(row["outtime"]) if not pd.isna(row["outtime"]) else None,
                    features=feature_values,
                    triage_rows=triage_rows,
                    vitals_rows=vitals_rows,
                    prior_admissions=admission_rows,
                    prior_ed_stays=ed_rows,
                    prior_diagnoses=diagnosis_rows,
                    prior_meds=med_rows,
                    source_rows=source_rows,
                    data_sources=[
                        "cohort.parquet",
                        (
                            "features_s4.parquet"
                            if (self.processed_dir / "features_s4.parquet").is_file()
                            else "features.parquet"
                        ),
                        "triage.parquet",
                        "vitalsign.parquet",
                        "admissions.parquet",
                        "edstays.parquet",
                        "diagnoses_icd.parquet",
                        "medrecon.parquet",
                        "diagnosis_rules.json",
                        "home_med_class_mapping.csv",
                    ],
                )
            )
        by_stay = {context.stay_id: context for context in result}
        return [by_stay[stay_id] for stay_id in stay_ids]

    @staticmethod
    def _row_records(
        frame: pd.DataFrame,
        table: str,
        stay_id: int,
        *,
        time_column: str | None,
        default_time: datetime | None = None,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for index, row in enumerate(frame.to_dict("records"), start=1):
            stamp = _timestamp(row[time_column]) if time_column else default_time
            if stamp is None:
                raise ValueError("A triage observation has no encounter time.")
            source_id = f"{table}:{stay_id}:{index}"
            values = {
                key: value
                for key, value in row.items()
                if key not in {"stay_id", "subject_id"}
            }
            rows.append(
                {
                    "source_table": table,
                    "source_id": source_id,
                    "time": stamp.isoformat(),
                    "values": values,
                    "subject_id": int(row["subject_id"]),
                }
            )
        return rows

    @staticmethod
    def _history_records(
        frame: pd.DataFrame,
        stay_id: int,
        *,
        id_column: str,
        time_column: str,
        table: str,
        output_id_name: str,
    ) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        selected = frame[frame["current_stay_id"] == stay_id]
        output: list[dict[str, Any]] = []
        for row in selected.to_dict("records"):
            source_row_id = row[id_column]
            if table == "diagnoses_icd":
                source_id = f"{table}:{source_row_id}:{row.get('seq_num', 0)}"
            else:
                source_id = f"{table}:{source_row_id}"
            output.append(
                {
                    "source_table": table,
                    "source_id": source_id,
                    "time": _iso(row[time_column]),
                    "values": {
                        output_id_name: int(source_row_id),
                        **{
                            key: value
                            for key, value in row.items()
                            if key not in {"current_stay_id", id_column, time_column}
                        },
                    },
                }
            )
        return output

    @staticmethod
    def _medication_records(frame: pd.DataFrame, stay_id: int) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        selected = frame[frame["current_stay_id"] == stay_id]
        output: list[dict[str, Any]] = []
        for index, row in enumerate(selected.to_dict("records"), start=1):
            source_id = f"medrecon:{row['prior_stay_id']}:{index}"
            output.append(
                {
                    "source_table": "medrecon",
                    "source_id": source_id,
                    "time": _iso(row["charttime"]),
                    "values": {
                        "feature_column": row["feature_column"],
                        "etcdescription": row["etcdescription"],
                        "etc_rn": row["etc_rn"],
                    },
                }
            )
        return output


def load_encounters(stay_ids: list[int], data_dir: str = "demo") -> list[EncounterContext]:
    reader = EncounterReader(data_dir)
    try:
        return reader.load_many(stay_ids)
    finally:
        reader.close()


def load_encounter(stay_id: int, data_dir: str = "demo") -> EncounterContext:
    return load_encounters([int(stay_id)], data_dir)[0]
