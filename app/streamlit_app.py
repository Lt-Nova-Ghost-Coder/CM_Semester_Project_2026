"""DEMO-only encounter explorer and report-only aggregate results dashboard."""

from __future__ import annotations

import html
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents import prediction  # noqa: E402
from agents import labs  # noqa: E402
from agents.intake import EncounterContext, load_encounter  # noqa: E402
from agents.reporting import render_json  # noqa: E402
from agents.schemas import Claim, EvidenceItem, VerifiedResult  # noqa: E402
from agents.text import normalize_abbreviations, parse_text  # noqa: E402
from agents.vitals import FIELD_RULES, clean_value  # noqa: E402
from agents.workflow import run_contexts  # noqa: E402


METRICS_DIR = ROOT / "outputs" / "metrics"
DEMO_CASES_DIR = ROOT / "data" / "demo_cases"
ELIGIBLE_STAY_IDS_PATH = DEMO_CASES_DIR / "eligible_demo_stay_ids.json"
CATEGORY_COLORS = {
    "NEURO": "#0072B2",
    "CARDIAC_CIRC": "#D55E00",
    "RESPIRATORY": "#009E73",
    "GI_ABDOMINAL": "#E69F00",
    "INFECTION_FEVER": "#CC79A7",
    "GU_RENAL": "#56B4E9",
    "MSK": "#B8860B",
    "INJURY": "#332288",
    "PSYCH_SUBSTANCE": "#88CCEE",
    "METABOLIC_ENDO_HEME": "#44AA99",
    "OTHER": "#999999",
}


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required dashboard data is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(name: str) -> Any:
    return _read_json(METRICS_DIR / name)


def _load_demo_stay_ids() -> tuple[list[int], list[int]]:
    curated_data = _read_json(DEMO_CASES_DIR / "curated_cases.json")
    curated = [int(value) for value in curated_data["stay_ids"]]
    if not curated:
        raise ValueError("Curated DEMO case list cannot be empty.")
    if not ELIGIBLE_STAY_IDS_PATH.is_file():
        st.warning("Eligibility list not found; showing curated cases only.")
        return curated, curated
    eligible = [int(value) for value in _read_json(ELIGIBLE_STAY_IDS_PATH)]
    eligible_set = set(eligible)
    if any(value not in eligible_set for value in curated):
        raise ValueError("Curated cases must be included in the safe DEMO stay allowlist.")
    ordered = list(dict.fromkeys(curated + eligible))
    return ordered, curated


@st.cache_data(show_spinner=False)
def _load_demo_context(stay_id: int) -> EncounterContext:
    return load_encounter(int(stay_id), data_dir="demo")


@st.cache_resource(show_spinner=False)
def _load_demo_model_resources() -> dict[str, Any]:
    return prediction._load_artifacts("demo")


@st.cache_resource(show_spinner="Warming the frozen model on the first curated DEMO case...")
def _warm_demo_model(stay_id: int) -> bool:
    context = _load_demo_context(stay_id)
    _load_demo_model_resources()
    prediction.predict(context, data_dir="demo")
    return True


def _warm_model_on_app_start() -> None:
    if not _model_bundle_available():
        return
    curated_data = _read_json(DEMO_CASES_DIR / "curated_cases.json")
    curated_ids = [int(value) for value in curated_data["stay_ids"]]
    if not curated_ids:
        raise ValueError("Curated DEMO case list cannot be empty.")
    _warm_demo_model(curated_ids[0])


def _model_bundle_available() -> bool:
    for model_dir in (ROOT / "models" / "demo", ROOT / "models" / "full"):
        config_path = model_dir / "frozen_config.json"
        vocabulary_path = model_dir / "tfidf_vocabulary.json"
        if not config_path.is_file() or not vocabulary_path.is_file():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        bundle_name = config.get("models", {}).get("S3_gbt")
        if bundle_name and (model_dir / bundle_name).is_file():
            return True
    return False


def _precomputed_results() -> dict[int, VerifiedResult]:
    path = DEMO_CASES_DIR / "verified_results_demo.json"
    if not path.is_file():
        return {}
    values = json.loads(path.read_text(encoding="utf-8"))
    return {
        int(payload["encounter_id"]): VerifiedResult.from_dict(payload)
        for payload in values
    }


@st.cache_data(show_spinner=False)
def _load_demo_labs(stay_id: int) -> list[dict[str, Any]] | None:
    path = ROOT / "data" / "processed" / "demo" / "lab_features.parquet"
    if not path.is_file():
        return None
    sql_path = str(path).replace("'", "''")
    connection = duckdb.connect(database=":memory:")
    try:
        columns = [
            row[0]
            for row in connection.execute(
                f"DESCRIBE SELECT * FROM read_parquet('{sql_path}')"
            ).fetchall()
        ]
        if "stay_id" not in columns:
            raise ValueError("DEMO lab_features.parquet must contain stay_id.")
        frame = connection.execute(
            f"SELECT * FROM read_parquet('{sql_path}') WHERE stay_id = ?",
            [int(stay_id)],
        ).fetchdf()
        return frame.to_dict("records")
    finally:
        connection.close()


def _downgraded_kind_labels(result: VerifiedResult) -> dict[str, str]:
    labels: dict[str, str] = {}
    for entry in result.downgraded_claims:
        claim = entry.get("claim")
        if isinstance(claim, dict):
            claim_id = claim.get("claim_id")
        elif isinstance(claim, Claim):
            claim_id = claim.claim_id
        else:
            continue
        if entry.get("original_kind") == "implausible_discordance":
            labels[str(claim_id)] = "Rapid change (flagged for review)"
    return labels


def _all_claims(result: VerifiedResult) -> dict[str, Claim]:
    claims = {claim.claim_id: claim for claim in result.kept_claims}
    for entry in result.downgraded_claims + result.rejected_claims:
        claim = entry.get("claim")
        if isinstance(claim, dict):
            claim = Claim(**claim)
        if isinstance(claim, Claim):
            claims[claim.claim_id] = claim
    return claims


def _all_evidence(result: VerifiedResult) -> dict[str, EvidenceItem]:
    return {
        item.evidence_id: item
        for output in result.agent_outputs
        for item in output.findings
    }


def _evidence_summary(
    claim: Claim | None,
    evidence_by_id: dict[str, EvidenceItem],
) -> list[str]:
    if claim is None or not claim.evidence_ids:
        return ["none cited"]
    lines = []
    for evidence_id in claim.evidence_ids:
        evidence = evidence_by_id.get(evidence_id)
        if evidence is None:
            lines.append(f"{evidence_id}: source unavailable")
            continue
        value = f"{evidence.value}"
        if evidence.unit:
            value += f" {evidence.unit}"
        lines.append(
            f"{evidence.source_table} · {evidence.source_id} · "
            f"{evidence.time or 'time unavailable'} · {evidence.item}={value}"
        )
    return lines


def _format_claims(
    claims: list[Claim],
    evidence_by_id: dict[str, EvidenceItem],
    kind_labels: dict[str, str] | None = None,
) -> None:
    if not claims:
        st.caption("No claims.")
        return
    for claim in claims:
        with st.container(border=True):
            display_kind = (kind_labels or {}).get(claim.claim_id, claim.kind)
            st.markdown(f"**{display_kind}** — {claim.text}")
            for line in _evidence_summary(claim, evidence_by_id):
                st.caption(line)


def _baseline_claims(
    result: VerifiedResult,
    top_groups: dict[str, float] | None,
) -> list[Claim]:
    groups = list((top_groups or {}).items())[:3]
    if not groups:
        return [
            Claim(
                claim_id=f"baseline-{result.encounter_id}-{index}",
                text=(
                    f"{candidate.label} appears in the top-five model ranking "
                    f"(model score {candidate.model_score:.4f})."
                ),
                evidence_ids=[],
                kind="note",
            )
            for index, candidate in enumerate(result.candidate_conditions[:5], start=1)
        ]
    return [
        Claim(
            claim_id=f"baseline-{result.encounter_id}-{candidate_index}-{group}",
            text=(
                f"{candidate.label} is associated with model feature group "
                f"{group} (contribution {score:.4f})."
            ),
            evidence_ids=[],
            kind="note",
        )
        for candidate_index, candidate in enumerate(result.candidate_conditions, start=1)
        for group, score in groups
    ]


def _cohort_flow() -> list[tuple[str, int]]:
    path = ROOT / "outputs" / "cohort_report.md"
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        heading = lines.index("## Cohort flow")
    except ValueError:
        return []
    values: list[tuple[str, int]] = []
    for line in lines[heading + 1 :]:
        if not line.strip().startswith("|"):
            if values:
                break
            continue
        cells = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(cells) != 2 or cells[0] == "Cohort step" or set(cells[0]) <= {"-", ":"}:
            continue
        try:
            values.append((cells[0], int(cells[1].replace(",", ""))))
        except ValueError as exc:
            raise ValueError("Cohort-flow aggregate contains a non-integer count.") from exc
    return values


def _add_graph_diagram() -> None:
    diagram = """
    <div style="font-family:Arial,sans-serif;overflow-x:auto">
      <svg viewBox="0 0 1060 250" role="img" aria-label="Fixed ED assessment workflow"
           style="width:100%;min-width:760px;height:auto">
        <defs>
          <marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3"
                  orient="auto" markerUnits="strokeWidth">
            <path d="M0,0 L0,6 L9,3 z" fill="#444"></path>
          </marker>
        </defs>
        <g fill="#eaf2f8" stroke="#35607a" stroke-width="2">
          <rect x="15" y="95" width="130" height="55" rx="9"/>
          <rect x="195" y="25" width="135" height="48" rx="9"/>
          <rect x="195" y="87" width="135" height="48" rx="9"/>
          <rect x="195" y="149" width="135" height="48" rx="9"/>
          <rect x="380" y="25" width="135" height="48" rx="9"/>
          <rect x="380" y="149" width="135" height="48" rx="9"/>
          <rect x="570" y="95" width="145" height="55" rx="9"/>
          <rect x="770" y="95" width="120" height="55" rx="9"/>
          <rect x="935" y="95" width="110" height="55" rx="9"/>
        </g>
        <g stroke="#444" stroke-width="2" fill="none" marker-end="url(#arrow)">
          <path d="M145 122 L190 122"/>
          <path d="M330 49 C450 49 470 94 565 112"/>
          <path d="M330 111 L565 120"/>
          <path d="M330 173 C450 173 470 132 565 128"/>
          <path d="M515 49 C545 49 545 95 570 109"/>
          <path d="M515 173 C545 173 545 137 570 132"/>
          <path d="M715 122 L765 122"/>
          <path d="M890 122 L930 122"/>
          <path d="M830 153 C830 220 640 220 640 154"/>
        </g>
        <g fill="#142d3d" text-anchor="middle" font-size="16" font-weight="600">
          <text x="80" y="128">Intake</text>
          <text x="262" y="55">Vitals</text><text x="262" y="117">Labs</text>
          <text x="262" y="179">Text</text><text x="447" y="55">History</text>
          <text x="447" y="179">Prediction</text>
          <text x="642" y="128">Coordinator</text>
          <text x="830" y="128">Verifier</text>
          <text x="990" y="128">Report</text>
        </g>
        <text x="830" y="238" text-anchor="middle" fill="#444" font-size="13">
          bounded re-check: at most 2 retries
        </text>
      </svg>
    </div>
    """
    st.markdown(diagram, unsafe_allow_html=True)


def _render_overview() -> None:
    st.subheader("A fixed, cutoff-bounded research workflow")
    st.write(
        "A rule-based multi-agent prototype ranks ED diagnosis categories from "
        "information available at a declared assessment cutoff, then checks claims "
        "against cited evidence."
    )
    st.markdown(
        "**Pitch:** combine a frozen model ranking with transparent, time-bounded "
        "evidence checks for human research review."
    )
    _add_graph_diagram()
    flow_image = ROOT / "outputs" / "figures" / "fig9_cohort_flow.png"
    if flow_image.is_file():
        st.image(str(flow_image), caption="Cohort flow (aggregate counts)")
    else:
        flow = _cohort_flow()
        if flow:
            figure = go.Figure(
                go.Funnel(
                    y=[row[0] for row in flow],
                    x=[row[1] for row in flow],
                    marker={"color": "#0072B2"},
                    textinfo="value+percent initial",
                )
            )
            figure.update_layout(
                title="Cohort flow (aggregate counts)",
                xaxis_title="ED stays",
                yaxis_title="Cohort step",
            )
            st.plotly_chart(figure, use_container_width=True)
        else:
            st.info("Cohort-flow aggregate numbers are unavailable.")
    st.markdown(
        """
        **Assessment cutoff:** two hours after ED arrival. Only observations at or
        before the cutoff can support the encounter assessment. Historical evidence
        must precede arrival; later observations and labels are excluded from the
        live workflow. TEST-split DEMO-overlap stays are excluded from the explorer.
        """
    )


def _chart_vitals(context: EncounterContext) -> None:
    fields = list(FIELD_RULES)
    titles = [
        "Temperature (°F)",
        "Heart rate (bpm)",
        "Respiratory rate (/min)",
        "Oxygen saturation (%)",
        "Systolic BP (mmHg)",
        "Diastolic BP (mmHg)",
    ]
    figure = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=titles,
        shared_xaxes=True,
        vertical_spacing=0.10,
        horizontal_spacing=0.12,
    )
    all_numeric_values: dict[str, list[float]] = {field: [] for field in fields}
    all_rows = [
        ("Triage", context.triage_rows, "diamond"),
        ("In-window vitals", context.vitals_rows, "circle"),
    ]
    for label, rows, symbol in all_rows:
        for field in fields:
            x_values, y_values, source_ids = [], [], []
            for row in rows:
                value = clean_value(field, row["values"].get(field))
                if value is None:
                    continue
                x_values.append(row["time"])
                y_values.append(value)
                source_ids.append(row["source_id"])
                all_numeric_values[field].append(value)
            if not x_values:
                continue
            index = fields.index(field)
            figure.add_trace(
                go.Scatter(
                    x=x_values,
                    y=y_values,
                    mode="lines+markers" if label == "In-window vitals" else "markers",
                    name=label,
                    legendgroup=label,
                    showlegend=index == 0,
                    marker={"symbol": symbol, "size": 10},
                    line={"width": 1.5},
                    customdata=source_ids,
                    hovertemplate=(
                        "%{x}<br>%{y:.1f}<br>source row: %{customdata}<extra>"
                        + label
                        + "</extra>"
                    ),
                ),
                row=index // 2 + 1,
                col=index % 2 + 1,
            )

    low_thresholds = {
        "temperature": (96.8, 100.4),
        "heartrate": (50.0, 100.0),
        "resprate": (None, 20.0),
        "o2sat": (92.0, None),
        "sbp": (90.0, 180.0),
    }
    for index, field in enumerate(fields):
        values = all_numeric_values[field]
        if not values:
            continue
        low, high = low_thresholds.get(field, (None, None))
        thresholds = [value for value in (low, high) if value is not None]
        bottom = min(values + thresholds)
        top = max(values + thresholds)
        padding = max((top - bottom) * 0.08, 1.0)
        bottom -= padding
        top += padding
        row, col = index // 2 + 1, index % 2 + 1
        if low is not None and field != "o2sat":
            figure.add_hrect(
                y0=bottom, y1=low, fillcolor="#D55E00", opacity=0.12,
                line_width=0, row=row, col=col,
            )
        elif field == "o2sat" and low is not None:
            figure.add_hrect(
                y0=bottom, y1=low, fillcolor="#D55E00", opacity=0.12,
                line_width=0, row=row, col=col,
            )
        if high is not None:
            figure.add_hrect(
                y0=high, y1=top, fillcolor="#D55E00", opacity=0.12,
                line_width=0, row=row, col=col,
            )
        if low is not None:
            figure.add_hline(y=low, line_dash="dot", line_color="#A33", row=row, col=col)
        if high is not None:
            figure.add_hline(y=high, line_dash="dot", line_color="#A33", row=row, col=col)
        figure.update_yaxes(range=[bottom, top], row=row, col=col)

    figure.update_layout(
        height=760,
        title="Triage and in-window vital measurements",
        font={"size": 15},
        legend={
            "orientation": "h",
            "x": 0.5,
            "xanchor": "center",
            "y": 1.03,
            "yanchor": "bottom",
            "font": {"size": 14},
        },
        margin={"t": 105, "b": 55},
    )
    figure.update_xaxes(
        tickformat="%H:%M",
        nticks=4,
        tickangle=0,
        tickfont={"size": 14},
    )
    figure.update_xaxes(title_text="Observation time", row=3)
    figure.update_yaxes(tickfont={"size": 14})
    for annotation in figure.layout.annotations:
        annotation.font.size = 16
    st.plotly_chart(figure, use_container_width=True)
    st.caption(
        "Shaded bands indicate fixed screening thresholds, not diagnoses. "
        "DBP has no screening flag in this workflow."
    )


def _render_complaint(context: EncounterContext, result: VerifiedResult) -> None:
    complaint = ""
    if context.triage_rows:
        value = context.triage_rows[0]["values"].get("chiefcomplaint")
        if isinstance(value, str):
            complaint = value
    st.markdown("**Chief complaint (DEMO open data)**")
    if not complaint.strip():
        st.caption("No complaint text available.")
        return
    normalized = normalize_abbreviations(complaint)
    matches = parse_text(complaint)
    pieces: list[str] = []
    cursor = 0
    for concept, start, end, polarity in matches:
        pieces.append(html.escape(normalized[cursor:start]))
        color = {"PRESENT": "#d9f0e5", "NEGATED": "#f8d7da", "UNCERTAIN": "#fff0c2"}[
            polarity
        ]
        title = html.escape(f"{concept}: {polarity}")
        span = html.escape(normalized[start:end])
        pieces.append(
            f'<mark title="{title}" style="background:{color};padding:2px 3px">'
            f"{span}</mark>"
        )
        cursor = end
    pieces.append(html.escape(normalized[cursor:]))
    st.markdown(
        '<div style="font-size:1.05rem;line-height:1.7">'
        + "".join(pieces)
        + "</div>",
        unsafe_allow_html=True,
    )
    if matches:
        st.caption(
            "Detected concepts: "
            + ", ".join(f"{concept} ({polarity.lower()})"
                        for concept, _, _, polarity in matches)
        )
    else:
        st.caption("No lexicon concepts found.")
    st.caption("Text highlighting is rule-based and does not infer a diagnosis.")


def _render_history(result: VerifiedResult) -> None:
    history_output = next(
        (output for output in result.agent_outputs if output.node == "history"), None
    )
    if history_output is None or not history_output.findings:
        st.caption("No strictly prior history findings.")
        return
    diagnoses, medications, counts = [], [], []
    for evidence in history_output.findings:
        if evidence.item.startswith("prior_dx_"):
            diagnoses.append(str(evidence.value))
        elif evidence.item.startswith("home_med_class_"):
            medications.append(str(evidence.value))
        elif evidence.item in {"prior_admission", "prior_ed_stay"}:
            counts.append(evidence.item.replace("_", " "))
    if diagnoses:
        st.markdown("**Prior diagnosis categories**")
        st.write(" · ".join(sorted(set(diagnoses))))
    if medications:
        st.markdown("**Home-medication classes**")
        st.write(" · ".join(sorted(set(medications))))
    if counts:
        st.caption(
            f"Strictly prior records: {counts.count('prior admission')} admissions, "
            f"{counts.count('prior ed stay')} ED stays."
        )


def _render_labs(result: VerifiedResult, context: EncounterContext) -> bool:
    output = next(
        (item for item in result.agent_outputs if item.node == "labs"), None
    )
    selection = result.model_selection
    selected_model = selection.get("selected_model", "S3")
    st.markdown(f"**Selected model:** {selected_model}")
    st.caption(selection.get("selection_reason", "Model-selection reason unavailable."))
    st.caption(
        f"Available laboratory tests: "
        f"{selection.get('available_laboratory_tests', 0)}"
    )
    st.caption(
        f"Model artifact: {selection.get('model_artifact_version', 'unavailable')}"
    )
    if selection.get("workflow_status") == "DEGRADED":
        st.warning(
            "Laboratory processing was degraded. The workflow used S3 fallback; "
            "review the warnings below."
        )
    if output is None:
        st.warning("Laboratory status is unavailable; the result may be precomputed.")
        return False
    if output.status == "SOURCE_UNAVAILABLE":
        st.info("Laboratory source unavailable. This prediction uses S3.")
    elif output.status == "NO_USABLE_EVIDENCE":
        st.info("No usable laboratory evidence by the cutoff. This prediction uses S3.")
    elif output.status == "ERROR":
        st.error("Laboratory processing failed. The prediction uses degraded S3 fallback.")
    elif output.status == "SYNTHETIC_AVAILABLE":
        st.warning(
            "Synthetic dashboard fixture only — not a MIMIC patient and not model evaluation."
        )
    for note in output.notes:
        if "Troponin I is unsupported" in note:
            st.caption(note)
    if not output.findings:
        return False
    records = []
    for item in output.findings:
        measured = item.time or "unknown"
        available = item.available_time or "unknown"
        try:
            arrival_delta = (
                datetime.fromisoformat(available) - context.intime
            ).total_seconds() / 3600
        except (TypeError, ValueError):
            arrival_delta = None
        records.append(
            {
                "Test": item.item,
                "Value": item.value,
                "Unit": item.unit or "not recorded",
                "Reference range": (
                    f"{item.reference_range_lower}–{item.reference_range_upper}"
                    if item.reference_range_lower is not None
                    and item.reference_range_upper is not None
                    else "not recorded/valid"
                ),
                "Recorded range status": item.flag or "not assigned",
                "Measured at": measured,
                "Result available at": available,
                "Result available after arrival (hours)": (
                    f"{arrival_delta:+.2f}" if arrival_delta is not None else "unknown"
                ),
                "Provenance": item.provenance or "unspecified",
            }
        )
    st.dataframe(records, hide_index=True, use_container_width=True)
    return True


def _render_candidate_details(result: VerifiedResult) -> None:
    claim_by_id = _all_claims(result)
    evidence_by_id = _all_evidence(result)
    kind_labels = _downgraded_kind_labels(result)
    for rank, candidate in enumerate(result.candidate_conditions[:5], start=1):
        color = CATEGORY_COLORS.get(candidate.label, "#999999")
        with st.expander(f"{rank}. {candidate.label} — model score {candidate.model_score:.4f}"):
            support = [
                claim_by_id[identifier]
                for identifier in candidate.supporting_claims
                if identifier in claim_by_id
            ]
            opposing = [
                claim_by_id[identifier]
                for identifier in candidate.opposing_or_missing_claims
                if identifier in claim_by_id
                and claim_by_id[identifier].kind != "missing"
            ]
            missing = [
                claim_by_id[identifier]
                for identifier in candidate.opposing_or_missing_claims
                if identifier in claim_by_id
                and claim_by_id[identifier].kind == "missing"
            ]
            first, second, third = st.columns(3)
            with first:
                st.markdown("**Supporting**")
                _format_claims([item for item in support if item.kind != "missing"],
                               evidence_by_id, kind_labels)
            with second:
                st.markdown("**Opposing**")
                _format_claims(opposing, evidence_by_id, kind_labels)
            with third:
                st.markdown("**Missing evidence**")
                _format_claims(missing, evidence_by_id, kind_labels)


def _render_encounter() -> None:
    stay_ids, curated_ids = _load_demo_stay_ids()
    if not stay_ids:
        st.error("No eligible DEMO stays are available. Run src/make_demo_cases.py.")
        return
    options = [str(value) for value in stay_ids]
    selected = st.selectbox(
        "DEMO stay (curated examples first)",
        options=options,
        index=0,
        format_func=lambda value: (
            f"{value} · curated" if int(value) in curated_ids else value
        ),
    )
    st.caption(
        "Cases are selected to illustrate features, not to be representative. "
        "Corrected S4 FULL VAL top-1 66.51%, top-3 88.66% (60,588 stays)."
    )
    stay_id = int(selected)
    if st.session_state.get("active_demo_stay") != stay_id:
        st.session_state.pop("active_result_json", None)
        st.session_state.pop("active_top_groups", None)
        st.session_state["active_demo_stay"] = stay_id

    available = _model_bundle_available()
    if not available:
        st.warning(
            "The local frozen model bundle is unavailable. Showing a precomputed "
            "DEMO-only result when one exists."
        )
        fallback = _precomputed_results().get(stay_id)
        if fallback is None:
            st.info("No precomputed result exists for this stay; choose a curated case.")
            return
        st.session_state["active_result_json"] = fallback.to_dict()
        st.session_state["active_top_groups"] = None
    if available:
        synthetic_demo = st.checkbox(
            "Show synthetic laboratory evidence fixture (not a real patient)",
            value=False,
            key=f"synthetic_lab_{stay_id}",
        )
        if st.button("Run workflow for selected DEMO stay", type="primary"):
            try:
                context = _load_demo_context(stay_id)
                lab_output = (
                    labs.synthetic_fixture(context)
                    if synthetic_demo
                    else labs.run(context, "demo")
                )
                prediction_result = prediction.predict(
                    context,
                    data_dir="demo",
                    lab_output=lab_output,
                    allow_synthetic=synthetic_demo,
                )
                result = run_contexts(
                    [context],
                    data_dir="demo",
                    verify=True,
                    prediction_results=[prediction_result],
                    lab_outputs=[lab_output],
                    allow_synthetic=synthetic_demo,
                )[0]
                _, top_groups, _, _ = prediction_result
            except (FileNotFoundError, ValueError) as exc:
                st.error(f"Cannot run the live DEMO workflow: {exc}")
                return
            st.session_state["active_result_json"] = result.to_dict()
            st.session_state["active_top_groups"] = top_groups

    payload = st.session_state.get("active_result_json")
    if payload is None:
        st.caption("Select a DEMO stay and run the live workflow to inspect it.")
        return
    result = VerifiedResult.from_dict(payload)
    try:
        context = _load_demo_context(stay_id)
    except FileNotFoundError as exc:
        st.error(f"Cannot load the selected DEMO encounter: {exc}")
        return

    st.markdown(f"### DEMO encounter `{result.encounter_id}`")
    st.caption(f"Assessment cutoff: {result.assessment_cutoff}")
    text_output = next(
        (output for output in result.agent_outputs if output.node == "text"), None
    )
    concept_count = len(text_output.findings) if text_output else 0
    lab_output = next(
        (item for item in result.agent_outputs if item.node == "labs"), None
    )
    lab_available = bool(lab_output and lab_output.findings)
    history_output = next(
        (output for output in result.agent_outputs if output.node == "history"), None
    )
    history_count = len(history_output.findings) if history_output else 0
    chips = [
        ("Vitals in window", "yes" if context.vitals_rows else "no"),
        ("Labs", "available" if lab_available else "not available"),
        ("Complaint concepts", str(concept_count)),
        ("History findings", str(history_count)),
    ]
    st.markdown(
    " ".join(
        f'<span style="display:inline-block;'
        f'margin:2px 5px 8px 0;'
        f'padding:6px 10px;'
        f'border-radius:14px;'
        f'background:#eaf2f8;'
        f'color:#142d3d;'
        f'font-weight:500;">'
        f'{html.escape(label)}: '
        f'<b>{html.escape(value)}</b>'
        f'</span>'
        for label, value in chips
    ),
    unsafe_allow_html=True,
)
    left, right = st.columns([1.25, 0.75])
    with left:
        _chart_vitals(context)
    with right:
        st.markdown("#### Labs")
        _render_labs(result, context)
        st.markdown("#### Chief complaint")
        _render_complaint(context, result)
        st.markdown("#### History")
        _render_history(result)

    st.markdown("#### Ranked candidates")
    candidates = result.candidate_conditions[:5]
    st.markdown(
        "**Top three:** "
        + " · ".join(candidate.label for candidate in candidates[:3])
    )
    chart = px.bar(
        x=[candidate.model_score for candidate in candidates],
        y=[candidate.label for candidate in candidates],
        orientation="h",
        color=[candidate.label for candidate in candidates],
        color_discrete_map=CATEGORY_COLORS,
        labels={"x": "Model score", "y": "Diagnosis category", "color": "Category"},
    )
    chart.update_layout(
        height=330,
        yaxis={"autorange": "reversed"},
        showlegend=False,
        margin={"l": 10, "r": 15, "t": 10, "b": 35},
    )
    st.plotly_chart(chart, use_container_width=True)
    st.caption("model score, not a calibrated probability")
    lab_model_explanations = [
        claim
        for claim in result.kept_claims
        if claim.claim_id.startswith("lab-model-")
    ]
    if lab_model_explanations:
        st.markdown("#### Evidence-linked laboratory model explanation")
        st.caption(
            "Per-encounter attribution magnitude is non-directional and does not "
            "establish diagnosis or causality."
        )
        _format_claims(lab_model_explanations, _all_evidence(result))
    _render_candidate_details(result)

    st.markdown("#### Verification")
    st.write(f"**Status:** {result.verification_status}")
    st.write("**Caveat codes:** " + (", ".join(result.caveats) if result.caveats else "none"))
    if result.downgraded_claims:
        st.markdown("**Downgraded claims and reasons**")
        kind_labels = _downgraded_kind_labels(result)
        for entry in result.downgraded_claims:
            claim = entry.get("claim")
            if isinstance(claim, dict):
                claim = Claim(**claim)
            if isinstance(claim, Claim):
                label = kind_labels.get(claim.claim_id, claim.kind)
                st.warning(
                    f"{label}: {claim.text} — "
                    f"{entry.get('reason', 'downgraded')}"
                )
    else:
        st.caption("No downgraded claims.")

    st.markdown("#### Single-pass baseline vs. verified workflow")
    top_groups = st.session_state.get("active_top_groups")
    baseline = _baseline_claims(result, top_groups)
    show_before_after = st.checkbox("Show before / after verification", value=True)
    all_claims_by_id = _all_claims(result)
    evidence_by_id = _all_evidence(result)
    if show_before_after:
        before_claims = list(all_claims_by_id.values())
        after_claims = list(result.kept_claims)
        col_baseline, col_before, col_after = st.columns(3)
        with col_baseline:
            st.markdown("**Single-pass baseline**")
            st.caption("No source cited.")
            _format_claims(baseline, evidence_by_id)
        with col_before:
            st.markdown("**Workflow before verification**")
            _format_claims(
                before_claims,
                evidence_by_id,
                _downgraded_kind_labels(result),
            )
        with col_after:
            st.markdown("**Workflow after verification**")
            _format_claims(
                after_claims,
                evidence_by_id,
                _downgraded_kind_labels(result),
            )
    else:
        col_baseline, col_workflow = st.columns(2)
        with col_baseline:
            st.markdown("**Single-pass baseline**")
            st.caption("No source cited.")
            _format_claims(baseline, evidence_by_id)
        with col_workflow:
            st.markdown("**Verified workflow claims**")
            _format_claims(
                list(result.kept_claims),
                evidence_by_id,
                _downgraded_kind_labels(result),
            )

    with st.expander("Agent trace"):
        st.json(result.action_log)
    st.download_button(
        "Download VerifiedResult JSON",
        data=render_json(result),
        file_name=f"demo_verified_result_{stay_id}.json",
        mime="application/json",
    )
    st.info(
        "Demo stays may overlap the model's training data, so accuracy is not reported "
        "for them."
    )


def _render_model_results() -> None:
    st.info(
        "Feature-set plots on this tab show preserved pre-correction VAL results. "
        "The authoritative corrected comparison is in "
        "outputs/feature_leakage_correction_v2/s4_model_report.md."
    )
    ablation = _metric("ablation.json")["feature_sets"]
    records = []
    for feature_set, models in ablation.items():
        for model_name, values in models.items():
            records.append({
                "Feature set": feature_set,
                "Model": model_name,
                "Macro-F1": values["macro_f1"],
                "CI low": values["macro_f1_ci_low"],
                "CI high": values["macro_f1_ci_high"],
            })
    figure = go.Figure()
    for model_name, color in (("logistic", "#0072B2"), ("gbt", "#D55E00")):
        subset = [row for row in records if row["Model"] == model_name]
        figure.add_trace(
            go.Scatter(
                x=[row["Feature set"] for row in subset],
                y=[row["Macro-F1"] for row in subset],
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": [row["CI high"] - row["Macro-F1"] for row in subset],
                    "arrayminus": [row["Macro-F1"] - row["CI low"] for row in subset],
                },
                mode="lines+markers",
                name=model_name,
                line={"color": color},
            )
        )
    figure.update_layout(
        title="Ablation performance with 95% confidence intervals",
        xaxis_title="Feature set",
        yaxis_title="Macro-F1",
    )
    st.plotly_chart(figure, use_container_width=True)

    class_data = _metric("per_class_f1.json")["classes"]
    category_names = list(class_data)
    class_figure = go.Figure()
    for feature_set, color in (("S0", "#0072B2"), ("S3", "#D55E00")):
        class_figure.add_trace(
            go.Bar(
                x=category_names,
                y=[class_data[name][feature_set] for name in category_names],
                name=feature_set,
                marker_color=color,
            )
        )
    class_figure.update_layout(
        barmode="group",
        title="Per-class F1: S0 vs S3 (GBT)",
        xaxis_title="Diagnosis category",
        yaxis_title="F1",
    )
    class_figure.update_xaxes(tickangle=-35)
    st.plotly_chart(class_figure, use_container_width=True)

    confusion = _metric("confusion_matrix_s3_gbt.json")
    classes = confusion["classes"]
    matrix = [[confusion["rows"][actual][pred] for pred in classes]
              for actual in classes]
    heatmap = go.Figure(
        go.Heatmap(
            z=matrix,
            x=classes,
            y=classes,
            colorscale="Viridis",
            colorbar={"title": "Row share"},
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Share: %{z:.3f}<extra></extra>",
        )
    )
    heatmap.update_layout(
        title="Row-normalized confusion matrix: S3 GBT",
        xaxis_title="Predicted class",
        yaxis_title="Actual class",
    )
    heatmap.update_xaxes(tickangle=-35)
    st.plotly_chart(heatmap, use_container_width=True)

    populations = _metric("populations.json")["feature_sets"]
    population_figure = go.Figure()
    for group, color in (("all", "#0072B2"), ("non-symptom", "#D55E00")):
        population_figure.add_trace(
            go.Scatter(
                x=list(populations),
                y=[populations[key][group]["macro_f1"] for key in populations],
                mode="lines+markers",
                name=group,
                line={"color": color},
            )
        )
    population_figure.update_layout(
        title="All stays vs. non-symptom population (GBT)",
        xaxis_title="Feature set",
        yaxis_title="Macro-F1",
    )
    st.plotly_chart(population_figure, use_container_width=True)
    population_table = [
        {
            "Feature set": feature_set,
            "Population": group,
            **values,
        }
        for feature_set, groups in populations.items()
        for group, values in groups.items()
    ]
    st.dataframe(population_table, hide_index=True, use_container_width=True)

    st.markdown("#### Label-permutation sanity check")
    st.caption("Chance is about 0.09 macro-F1.")
    st.dataframe(_metric("label_shuffle.json"), hide_index=True, use_container_width=True)
    lexicon = _metric("lexicon_coverage.json")
    st.markdown("#### Chief-complaint lexicon coverage")
    st.dataframe(lexicon["overall"], hide_index=True, use_container_width=True)


def _render_selective_prediction() -> None:
    abstention = _metric("abstention.json")["points"]
    curve = go.Figure(
        go.Scatter(
            x=[point["coverage"] for point in abstention],
            y=[point["top1_accuracy"] for point in abstention],
            mode="lines+markers",
            name="Top-1",
            line={"color": "#0072B2"},
        )
    )
    curve.add_trace(
        go.Scatter(
            x=[point["coverage"] for point in abstention],
            y=[point["top3_accuracy"] for point in abstention],
            mode="lines+markers",
            name="Top-3",
            line={"color": "#D55E00"},
        )
    )
    curve.update_layout(
        title="Selective prediction (FULL VAL)",
        xaxis_title="Coverage of stays kept",
        yaxis_title="Accuracy on kept stays",
        xaxis={"tickformat": ".0%"},
        yaxis={"tickformat": ".0%"},
    )
    st.plotly_chart(curve, use_container_width=True)

    accuracy = _metric("accuracy_by_status.json")
    status_rows = accuracy["full_status"]
    status_chart = go.Figure()
    for metric, color in (("top1_accuracy", "#0072B2"), ("top3_accuracy", "#D55E00")):
        status_chart.add_trace(go.Bar(
            x=[row["status"] for row in status_rows],
            y=[row[metric] for row in status_rows],
            name=metric.replace("_", " "),
            marker_color=color,
        ))
    status_chart.update_layout(
        barmode="group",
        title="Accuracy by verification status (FULL VAL)",
        xaxis_title="Verification status",
        yaxis_title="Accuracy",
        yaxis={"tickformat": ".0%"},
    )
    st.plotly_chart(status_chart, use_container_width=True)
    st.dataframe(accuracy["full_caveat_groups"], hide_index=True, use_container_width=True)

    counts = _metric("verifier_counts_by_kind.json")
    kind_chart = px.bar(
        counts,
        x="kind",
        y="count",
        color="dataset",
        barmode="group",
        color_discrete_map={"FULL VAL": "#0072B2", "DEMO": "#D55E00"},
        title="Verifier event counts by kind (FULL VAL and DEMO)",
    )
    kind_chart.update_layout(xaxis_title="Event kind", yaxis_title="Count")
    st.plotly_chart(kind_chart, use_container_width=True)

    st.markdown("#### Synthetic fault injection, not a result about real data")
    stress = _metric("synthetic_stress_test.json")
    stress_chart = go.Figure()
    for name, field, color in (
        ("With verifier", "catch_rate_with_verifier", "#0072B2"),
        ("Without verifier", "catch_rate_without_verifier", "#D55E00"),
    ):
        stress_chart.add_trace(go.Bar(
            x=[row["fault"] for row in stress],
            y=[row[field] for row in stress],
            name=name,
            marker_color=color,
        ))
    stress_chart.update_layout(
        barmode="group",
        xaxis_title="Injected fault",
        yaxis_title="Catch rate",
        yaxis={"tickformat": ".0%"},
    )
    stress_chart.update_xaxes(tickangle=-25)
    st.plotly_chart(stress_chart, use_container_width=True)


def _render_limitations() -> None:
    st.markdown(
        """
        - Billed diagnoses are imperfect labels and do not necessarily represent a
          definitive clinical diagnosis.
        - Data come from one medical centre and are retrospective.
        - Model scores are uncalibrated unless calibration passes a separate check.
        - The text-node lexicon covers about 65% of complaints in the reported FULL
          train+validation cohort.
        - Screening thresholds are not diagnoses.
        - Most cross-source checks are skipped because readings are missing or invalid.
        - The only review is by one student plus an AI second rater (exploratory).
        - There has been no clinical validation.
        """
    )


def _render_test_tab(test_files: list[Path]) -> None:
    if not test_files:
        st.info("TEST not yet evaluated")
        return
    st.subheader("Aggregate TEST metrics")
    for path in test_files:
        st.markdown(f"**{path.stem.replace('_', ' ')}**")
        st.json(_read_json(path))
    st.caption("Only aggregate TEST metrics are displayed.")


def main() -> None:
    st.set_page_config(page_title="ED Diagnosis Research Prototype", layout="wide")
    st.warning(
        "Research prototype only. Predicts broad ED diagnosis categories and is not "
        "a clinically validated diagnostic tool."
    )
    _warm_model_on_app_start()
    st.title("ED diagnosis category research prototype")
    test_files = sorted(METRICS_DIR.glob("test_*.json"))
    test_label = "TEST" if test_files else "TEST not yet evaluated"
    overview, encounter, model, selective, limitations, test_tab = st.tabs(
        [
            "Overview",
            "Encounter explorer",
            "Model results",
            "Selective prediction and verification",
            "Limitations and responsible use",
            test_label,
        ]
    )
    with overview:
        _render_overview()
    with encounter:
        _render_encounter()
    with model:
        _render_model_results()
    with selective:
        _render_selective_prediction()
    with limitations:
        _render_limitations()
    with test_tab:
        _render_test_tab(test_files)


if __name__ == "__main__":
    main()
