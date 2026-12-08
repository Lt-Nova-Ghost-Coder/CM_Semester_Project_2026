"""Dashboard safety and aggregate-export tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

import streamlit_app  # noqa: E402
from agents import intake  # noqa: E402
from make_demo_cases import (  # noqa: E402
    _demo_stay_ids,
    _exclude_full_test_stays,
    _full_split_by_stay,
)


APP_PATH = ROOT / "app" / "streamlit_app.py"
METRIC_FILES = {
    "ablation.json",
    "per_class_f1.json",
    "confusion_matrix_s3_gbt.json",
    "populations.json",
    "abstention.json",
    "accuracy_by_status.json",
    "verifier_counts_by_kind.json",
    "synthetic_stress_test.json",
    "label_shuffle.json",
    "lexicon_coverage.json",
}


def test_metrics_json_files_exist_and_parse() -> None:
    directory = ROOT / "outputs" / "metrics"
    assert METRIC_FILES.issubset({path.name for path in directory.glob("*.json")})
    for name in METRIC_FILES:
        payload = json.loads((directory / name).read_text(encoding="utf-8"))
        assert payload is not None


def test_full_test_overlap_is_excluded_from_demo_choices() -> None:
    full_splits = _full_split_by_stay()
    safe_ids = _exclude_full_test_stays(_demo_stay_ids(), full_splits)
    test_ids = {
        stay_id for stay_id, split in full_splits.items()
        if split == "test"
    }
    assert not (set(safe_ids) & test_ids)
    assert _exclude_full_test_stays(
        [101, 102, 103], {101: "train", 102: "test", 103: "val"}
    ) == [101, 103]


def test_app_renders_all_tabs_without_loading_full_per_stay_data() -> None:
    original_reader = intake.EncounterReader

    class DemoOnlyReader(original_reader):
        def __init__(self, data_dir: str = "demo") -> None:
            assert data_dir == "demo"
            super().__init__(data_dir)

    streamlit_app._load_demo_context.clear()
    streamlit_app._load_demo_model_resources.clear()
    streamlit_app._warm_demo_model.clear()
    with patch.object(intake, "EncounterReader", DemoOnlyReader):
        app = AppTest.from_file(str(APP_PATH)).run()
        assert not app.exception
        assert app.tabs
        assert len(app.tabs) == 6
        labels = [tab.label for tab in app.tabs]
        assert labels == [
            "Overview",
            "Encounter explorer",
            "Model results",
            "Selective prediction and verification",
            "Limitations and responsible use",
            "TEST not yet evaluated",
        ]
        assert "TEST not yet evaluated" in [element.value for element in app.info]
        run_button = next(
            widget for widget in app.button
            if widget.label == "Run workflow for selected DEMO stay"
        )
        run_button.click().run(timeout=30)
        assert not app.exception
        assert any(
            "Laboratory source unavailable. This prediction uses S3."
            in str(element.value)
            for element in app.info
        )
        warnings = [str(element.value) for element in app.warning]
        assert any(
            "Rapid change (flagged for review)" in warning
            and (
                "Change exceeds the screening rate limit; may be a measurement "
                "error or the effect of treatment; shown as a note, not as an error."
            )
            in warning
            for warning in warnings
        )
        assert any(
            "Rapid change (flagged for review)" in str(element.value)
            for element in app.markdown
        )
        captions = [str(element.value) for element in app.caption]
        assert any(
            "Cases are selected to illustrate features, not to be representative."
            in caption
            for caption in captions
        )

        specs = []
        for chart in app.get("plotly_chart"):
            spec = chart.proto.spec
            specs.append(json.loads(spec) if isinstance(spec, str) else spec)
        vitals = next(
            spec
            for spec in specs
            if spec.get("layout", {}).get("title", {}).get("text")
            == "Triage and in-window vital measurements"
        )
        layout = vitals["layout"]
        assert layout["height"] == 760
        assert layout["font"]["size"] == 15
        assert layout["legend"]["font"]["size"] == 14
        assert layout["legend"]["orientation"] == "h"
        y_axis_domains = {
            tuple(layout[f"yaxis{axis}"]["domain"] if axis > 1
                  else layout["yaxis"]["domain"])
            for axis in range(1, 7)
        }
        assert len(y_axis_domains) == 3
        assert len(layout["annotations"]) == 6
        assert all(annotation["font"]["size"] == 16 for annotation in layout["annotations"])
        assert all(trace["marker"]["size"] == 10 for trace in vitals["data"])
        assert layout["xaxis"]["tickformat"] == "%H:%M"
        assert layout["xaxis"]["nticks"] == 4
        assert layout["xaxis"]["tickangle"] == 0

        synthetic = next(
            widget
            for widget in app.checkbox
            if "synthetic laboratory evidence fixture" in widget.label
        )
        synthetic.check().run()
        next(
            widget for widget in app.button
            if widget.label == "Run workflow for selected DEMO stay"
        ).click().run(timeout=60)
        assert not app.exception
        assert any(
            "Synthetic dashboard fixture only" in str(element.value)
            for element in app.warning
        )
        assert any(
            "Selected model:** S4" in str(element.value)
            for element in app.markdown
        )
        assert any(
            "Evidence-linked laboratory model explanation" in str(element.value)
            for element in app.markdown
        )


def test_missing_eligibility_file_limits_dropdown_to_curated_cases(
    monkeypatch,
) -> None:
    original_is_file = Path.is_file

    def is_file(path: Path) -> bool:
        if path.name == "eligible_demo_stay_ids.json":
            return False
        return original_is_file(path)

    monkeypatch.setattr(Path, "is_file", is_file)
    app = AppTest.from_file(str(APP_PATH)).run()
    assert not app.exception

    curated = json.loads(
        (ROOT / "data" / "demo_cases" / "curated_cases.json").read_text(
            encoding="utf-8"
        )
    )["stay_ids"]
    options = [
        int(str(option).split(" · curated", maxsplit=1)[0])
        for option in app.selectbox[0].options
    ]
    assert options == curated
    assert "Eligibility list not found; showing curated cases only." in [
        str(element.value) for element in app.warning
    ]


def test_test_split_stays_are_not_selectable_in_app() -> None:
    full_splits = _full_split_by_stay()
    app_ids, _ = streamlit_app._load_demo_stay_ids()
    test_ids = {
        str(stay_id) for stay_id, split in full_splits.items()
        if split == "test"
    }
    assert not (set(map(str, app_ids)) & test_ids)


def test_app_source_does_not_reference_full_processed_tables() -> None:
    source = APP_PATH.read_text(encoding="utf-8").lower()
    assert "processed" + chr(92) + "full" not in source
    assert "processed/full" not in source
