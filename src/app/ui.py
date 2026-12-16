"""Enterprise SaaS underwriting portal mounted inside FastAPI at /ui."""

import html
import re
from collections.abc import Callable
from typing import Any

import gradio as gr
import pandas as pd

BANK_CSS = """
:root, body, .gradio-container, .dark {
    color-scheme: light !important;
    --body-background-fill: #f8fafc !important;
    --background-fill-primary: #ffffff !important;
    --background-fill-secondary: #f8fafc !important;
    --block-background-fill: #ffffff !important;
    --block-border-color: #e2e8f0 !important;
    --block-label-background-fill: #ffffff !important;
    --block-label-text-color: #111827 !important;
    --body-text-color: #111827 !important;
    --body-text-color-subdued: #64748b !important;
    --border-color-primary: #e2e8f0 !important;
    --input-background-fill: #ffffff !important;
    --input-border-color: #cbd5e1 !important;
    --table-even-background-fill: #ffffff !important;
    --table-odd-background-fill: #f8fafc !important;
    --table-border-color: #e2e8f0 !important;
    --table-row-focus: #eff6ff !important;
    --button-primary-background-fill: #1d4ed8 !important;
    --button-primary-background-fill-hover: #1e40af !important;
    --button-primary-text-color: #ffffff !important;
    background: #f8fafc !important;
    color: #111827 !important;
    font-variant-numeric: tabular-nums;
}
.gradio-container { max-width: 1360px !important; margin: 0 auto !important; }
.portal-header {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 14px 20px;
    margin-bottom: 10px;
}
.toolbar-card {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 6px !important;
    padding: 12px 16px !important;
    align-items: center !important;
    gap: 14px !important;
}
.toolbar-card label, .toolbar-card span { color: #111827 !important; font-weight: 500; }
.toolbar-card input {
    background-color: #ffffff !important;
    color: #111827 !important;
    border-color: #cbd5e1 !important;
    border-radius: 6px !important;
    font-variant-numeric: tabular-nums !important;
}
.compact-btn {
    width: 165px !important;
    min-width: 165px !important;
    max-width: 165px !important;
    height: 42px !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    align-self: center !important;
}
.tab-nav {
    border-bottom: 1px solid #e2e8f0 !important;
    background: transparent !important;
    margin-bottom: 12px !important;
}
.tab-nav button {
    border-radius: 0px !important;
    color: #64748b !important;
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    padding: 8px 14px !important;
}
.tab-nav button.selected {
    border-bottom: 2px solid #1d4ed8 !important;
    color: #111827 !important;
    font-weight: 600 !important;
}
.kpi-card {
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 14px 16px;
    background: #ffffff;
    font-variant-numeric: tabular-nums;
}
.kpi-label {
    font-size: 11px;
    font-weight: 600;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.kpi-value { font-size: 24px; font-weight: 600; color: #111827; margin-top: 4px; }
.gradio-container table, .gradio-container th, .gradio-container td {
    background-color: #ffffff !important;
    color: #111827 !important;
    border-color: #e2e8f0 !important;
    font-variant-numeric: tabular-nums !important;
}
.gradio-container th {
    background-color: #f8fafc !important;
    color: #334155 !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
}
.gradio-container td { padding: 10px 12px !important; vertical-align: top !important; }
.gradio-container code { background: transparent !important; color: #111827 !important; }
.pill {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
}
.pill-low { background: #dcfce7; color: #166534; }
.pill-med { background: #fef3c7; color: #92400e; }
.pill-high { background: #fee2e2; color: #991b1b; }
.detail-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 14px;
}
.reasons-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    overflow: hidden;
}
.reasons-head {
    padding: 12px 16px;
    border-bottom: 1px solid #e2e8f0;
    font-size: 13px;
    font-weight: 600;
    color: #111827;
    background: #f8fafc;
}
.reasons-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.reasons-table td {
    padding: 10px 16px;
    border-bottom: 1px solid #e2e8f0;
    color: #111827;
}
.reasons-table tr:last-child td { border-bottom: none; }
.batch-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    overflow: hidden;
    margin-top: 6px;
}
.batch-card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 16px;
    background: #f8fafc;
    border-bottom: 1px solid #e2e8f0;
    font-size: 13px;
    font-weight: 600;
    color: #111827;
}
.batch-scroll { max-height: 500px; overflow-y: auto; width: 100%; }
.batch-table {
    width: 100%;
    border-collapse: collapse;
    font-family: inherit;
    font-size: 13px;
    font-variant-numeric: tabular-nums;
}
.batch-table thead th {
    position: sticky;
    top: 0;
    z-index: 1;
    background: #f8fafc !important;
    color: #475569 !important;
    font-size: 12px;
    font-weight: 600;
    text-align: left;
    padding: 10px 14px;
    border: none !important;
    border-bottom: 1px solid #e2e8f0 !important;
    white-space: nowrap;
}
.batch-table tbody td {
    padding: 11px 14px;
    border: none !important;
    border-bottom: 1px solid #f1f5f9 !important;
    color: #111827 !important;
    vertical-align: top;
    line-height: 1.45;
}
.batch-table tbody tr:hover td { background: #f8fafc !important; }
"""

BANK_THEME = gr.themes.Default(primary_hue="blue", neutral_hue="slate", radius_size="sm")

_REASON_RE = re.compile(r"^(.*?)\s*\(([-+]?\d+(?:\.\d+)?\s*pts)\)$")


def _kpi_html(label: str, value: str) -> str:
    return (
        "<div class='kpi-card'>"
        f"<div class='kpi-label'>{html.escape(label)}</div>"
        f"<div class='kpi-value'>{html.escape(value)}</div>"
        "</div>"
    )


def _drilldown_placeholder(msg: str) -> str:
    return (
        "<div class='kpi-card' style='color:#64748b;font-size:13px;'>"
        f"{html.escape(msg)}</div>"
    )


def _render_applicant_detail(sk_id: int, row: pd.Series) -> str:
    tier = str(row["risk_tier"])
    action = str(row["action"])
    pill_cls = "pill-low" if tier == "Low" else ("pill-med" if tier == "Medium" else "pill-high")
    decision_html = (
        f"<span class='pill {pill_cls}'>{html.escape(action)} · {html.escape(tier)} risk</span>"
    )

    pd_str = f"{float(row['calibrated_pd']):.2%}"
    score_str = f"{float(row['credit_score']):.1f}"
    cards = (
        "<div class='detail-grid'>"
        "<div class='kpi-card'><div class='kpi-label'>Decision &amp; Risk Tier</div>"
        f"<div style='margin-top:8px;'>{decision_html}</div></div>"
        f"{_kpi_html('Calibrated PD', pd_str)}"
        f"{_kpi_html('Credit Score', score_str)}"
        f"{_kpi_html('History Status', str(row['history_status']))}"
        "</div>"
    )

    raw_reasons = [r.strip() for r in str(row["top_reasons"]).split(";") if r.strip()]
    if raw_reasons:
        rows_html = []
        for idx, item in enumerate(raw_reasons, start=1):
            m = _REASON_RE.match(item)
            desc, pts = (m.group(1), m.group(2)) if m else (item, "—")
            rows_html.append(
                "<tr>"
                f"<td style='width:36px;color:#64748b;font-weight:600;'>{idx}</td>"
                f"<td>{html.escape(desc)}</td>"
                f"<td style='width:110px;text-align:right;font-weight:600;color:#991b1b;'>"
                f"{html.escape(pts)}</td></tr>"
            )
        body = "".join(rows_html)
    else:
        body = (
            "<tr><td style='color:#64748b;'>No adverse-action drivers "
            "(applicant scored in the top bin across characteristics).</td></tr>"
        )

    reasons_card = (
        "<div class='reasons-card'>"
        f"<div class='reasons-head'>Applicant {sk_id} — Top 4 Adverse-Action Reasons</div>"
        f"<table class='reasons-table'><tbody>{body}</tbody></table>"
        "</div>"
    )
    return cards + reasons_card


def _render_batch_table(scored: pd.DataFrame, max_rows: int = 200) -> str:
    if scored.empty:
        return _drilldown_placeholder(
            "Upload an application CSV and click Score Batch to view scored applicants."
        )
    total = len(scored)
    view = scored.head(max_rows)
    shown_note = (
        f"Showing {len(view):,} of {total:,} applicants"
        if total > max_rows
        else f"{total:,} applicants"
    )
    rows_html: list[str] = []
    for _, r in view.iterrows():
        tier = str(r["risk_tier"])
        pill_cls = (
            "pill-low" if tier == "Low" else ("pill-med" if tier == "Medium" else "pill-high")
        )
        rows_html.append(
            "<tr>"
            f"<td style='white-space:nowrap;font-weight:600;'>{int(r['SK_ID_CURR'])}</td>"
            f"<td style='white-space:nowrap;'>{float(r['calibrated_pd']):.2%}</td>"
            f"<td style='white-space:nowrap;font-weight:600;'>{float(r['credit_score']):.1f}</td>"
            f"<td style='white-space:nowrap;'>"
            f"<span class='pill {pill_cls}'>{html.escape(tier)}</span></td>"
            f"<td style='white-space:nowrap;'>{html.escape(str(r['action']))}</td>"
            f"<td style='white-space:nowrap;color:#475569;'>"
            f"{html.escape(str(r['history_status']))}</td>"
            f"<td style='color:#334155;'>{html.escape(str(r['top_reasons']))}</td>"
            "</tr>"
        )
    return (
        "<div class='batch-card'>"
        "<div class='batch-card-head'>"
        "<span>Scored Applicants</span>"
        f"<span style='font-size:12px;font-weight:500;color:#64748b;'>{shown_note}</span>"
        "</div>"
        "<div class='batch-scroll'><table class='batch-table'>"
        "<thead><tr>"
        "<th>Applicant ID</th><th>Calibrated PD</th><th>Credit Score</th>"
        "<th>Risk Tier</th><th>Decision</th><th>History Status</th><th>Top Risk Drivers</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div></div>"
    )


def build_gradio_ui(
    state: dict[str, Any],
    score_fn: Callable[[pd.DataFrame, dict[str, Any], float, float], pd.DataFrame],
) -> gr.Blocks:
    """Build disciplined B2B enterprise SaaS underwriting portal."""
    c1_def = float(state["cutoff_1"])
    c2_def = float(state["cutoff_2"])

    def _run_batch(file_obj: Any, c1: float, c2: float) -> tuple[str, str, str, str, str]:
        if file_obj is None:
            return (
                _kpi_html("Total Applicants", "0"),
                _kpi_html("Auto-Approve", "0.0%"),
                _kpi_html("Manual Refer", "0.0%"),
                _kpi_html("Decline", "0.0%"),
                _render_batch_table(pd.DataFrame()),
            )
        c2 = max(c1, c2)
        df = pd.read_csv(file_obj.name)
        scored = score_fn(df, state, c1, c2)
        n = len(scored)
        app_pct = (scored["action"] == "Auto-approve").mean() * 100.0 if n else 0.0
        ref_pct = (scored["action"] == "Refer").mean() * 100.0 if n else 0.0
        dec_pct = (scored["action"] == "Decline").mean() * 100.0 if n else 0.0
        return (
            _kpi_html("Total Applicants", f"{n:,}"),
            _kpi_html("Auto-Approve", f"{app_pct:.1f}%"),
            _kpi_html("Manual Refer", f"{ref_pct:.1f}%"),
            _kpi_html("Decline", f"{dec_pct:.1f}%"),
            _render_batch_table(scored),
        )

    def _lookup_applicant(sk_id: str | None, c1: float, c2: float) -> str:
        if not sk_id or not str(sk_id).strip().isdigit():
            return _drilldown_placeholder("Enter a valid numeric Applicant ID (e.g. 100001).")
        sk_int = int(str(sk_id).strip())
        gold_pq = state["gold_pq"]
        if not gold_pq.exists():
            return _drilldown_placeholder("Gold snapshot is not mounted.")
        row_df = pd.read_parquet(gold_pq, filters=[("SK_ID_CURR", "==", sk_int)])
        if row_df.empty:
            return _drilldown_placeholder(f"Applicant {sk_int} was not found in Gold.")
        c2 = max(c1, c2)
        preds = state["model"].predict(row_df[state["all_features"]])
        r = preds.iloc[0].copy()
        p = float(r["calibrated_pd"])
        r["risk_tier"] = "Low" if p < c1 else ("Medium" if p < c2 else "High")
        r["action"] = "Auto-approve" if p < c1 else ("Refer" if p < c2 else "Decline")
        return _render_applicant_detail(sk_int, r)

    with gr.Blocks(title="Home Credit Risk Scorecard") as demo:
        gr.HTML(
            "<div class='portal-header'>"
            "<div style='font-size:17px;font-weight:600;color:#111827;'>"
            "Home Credit Risk Scorecard — Underwriting Portal</div>"
            "<div style='font-size:12px;color:#64748b;margin-top:2px;'>"
            "Calibrated PD · 600-base / PDO-20 scorecard · Three-tier underwriting decisions"
            "</div></div>"
        )
        with gr.Tabs():
            with gr.Tab("Batch Application Scoring"):
                with gr.Row(elem_classes=["toolbar-card"]):
                    csv_in = gr.File(
                        label="Upload Application CSV",
                        file_types=[".csv"],
                        height=88,
                        scale=3,
                    )
                    c1_in = gr.Slider(
                        0.01, 0.50, value=c1_def, step=0.005,
                        label="Cutoff 1 — Auto-Approve", scale=2,
                    )
                    c2_in = gr.Slider(
                        0.01, 0.50, value=c2_def, step=0.005,
                        label="Cutoff 2 — Decline", scale=2,
                    )
                    run_btn = gr.Button(
                        "Score Batch", variant="primary", scale=0, elem_classes=["compact-btn"]
                    )
                with gr.Row():
                    k_tot = gr.HTML(_kpi_html("Total Applicants", "0"))
                    k_app = gr.HTML(_kpi_html("Auto-Approve", "0.0%"))
                    k_ref = gr.HTML(_kpi_html("Manual Refer", "0.0%"))
                    k_dec = gr.HTML(_kpi_html("Decline", "0.0%"))
                out_tbl = gr.HTML(_render_batch_table(pd.DataFrame()))
                run_btn.click(
                    _run_batch,
                    inputs=[csv_in, c1_in, c2_in],
                    outputs=[k_tot, k_app, k_ref, k_dec, out_tbl],
                )

            with gr.Tab("Applicant Drill-Down"):
                with gr.Row(elem_classes=["toolbar-card"]):
                    id_in = gr.Textbox(
                        label="Applicant ID (SK_ID_CURR)", placeholder="e.g. 100001", scale=2
                    )
                    dc1_in = gr.Slider(
                        0.01, 0.50, value=c1_def, step=0.005, label="Cutoff 1", scale=2
                    )
                    dc2_in = gr.Slider(
                        0.01, 0.50, value=c2_def, step=0.005, label="Cutoff 2", scale=2
                    )
                    look_btn = gr.Button(
                        "Lookup Applicant",
                        variant="primary",
                        scale=0,
                        elem_classes=["compact-btn"],
                    )
                detail_html = gr.HTML(
                    _drilldown_placeholder(
                        "Enter an Applicant ID (SK_ID_CURR) and click Lookup Applicant."
                    )
                )
                look_btn.click(
                    _lookup_applicant, inputs=[id_in, dc1_in, dc2_in], outputs=detail_html
                )

    return demo
