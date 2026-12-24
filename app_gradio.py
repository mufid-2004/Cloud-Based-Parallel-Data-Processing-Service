"""
Gradio web interface for Cloud-Based Parallel Data Processing Service.
"""

import html
import json
import os
from pathlib import Path

import gradio as gr
import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots

from process import create_spark_session, run_full_pipeline

PROJECT_DIR = Path(os.environ.get("CLOUD_PROJECT_DIR", "/content/drive/MyDrive/cloud-project"))
if not PROJECT_DIR.exists():
    PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "output"

_spark = None


def get_spark():
    global _spark
    if _spark is None:
        _spark = create_spark_session()
    return _spark


def format_metrics_table(metrics: dict) -> str:
    rows = []
    for k, v in metrics.items():
        if isinstance(v, dict):
            v = json.dumps(v, ensure_ascii=False)
        rows.append(f"<tr><td><strong>{html.escape(str(k))}</strong></td><td>{html.escape(str(v))}</td></tr>")
    return f"<table style='width:100%; border-collapse:collapse;'>{''.join(rows)}</table>"


def format_analytics_results(analytics: list) -> tuple:
    html_parts = []
    charts = []

    for a in analytics:
        title = a.get("title", "Analysis")
        data = a.get("data", [])
        chart_type = a.get("chart_type", "bar")
        x_col = a.get("x")
        y_col = a.get("y")

        if data:
            df = pd.DataFrame(data)
            html_parts.append(f"<h4>{html.escape(str(title))}</h4>")
            html_parts.append(df.to_html(index=False, classes="table table-striped", border=0))

            try:
                if chart_type == "bar" and x_col and y_col:
                    charts.append(px.bar(df, x=x_col, y=y_col, title=title))
                elif chart_type == "pie" and x_col and y_col:
                    charts.append(px.pie(df, names=x_col, values=y_col, title=title))
            except Exception:
                pass

    return "".join(html_parts), charts



def combine_analytics_charts(charts: list):
    """Arrange analytics charts in a responsive two-column layout."""

    if not charts:
        return None

    if len(charts) == 1:
        return charts[0]

    import math

    chart_count = len(charts)
    cols = 2
    rows = math.ceil(chart_count / cols)

    specs = []

    for row in range(rows):
        row_specs = []

        for col in range(cols):
            index = row * cols + col

            if index < chart_count:
                chart = charts[index]
                trace_type = (
                    chart.data[0].type if chart.data else "bar"
                )

                if trace_type == "pie":
                    row_specs.append({"type": "domain"})
                else:
                    row_specs.append({"type": "xy"})
            else:
                row_specs.append(None)

        specs.append(row_specs)

    titles = []

    for chart in charts:
        title = getattr(
            getattr(chart.layout, "title", None),
            "text",
            None
        )
        titles.append(str(title or "Analytics"))

    combined = make_subplots(
        rows=rows,
        cols=cols,
        specs=specs,
        subplot_titles=titles,
        vertical_spacing=0.16,
        horizontal_spacing=0.12
    )

    for index, chart in enumerate(charts):
        row = (index // cols) + 1
        col = (index % cols) + 1

        for trace in chart.data:
            combined.add_trace(
                trace,
                row=row,
                col=col
            )

    combined.update_layout(
        title="Analytics Visualizations",
        height=max(450, rows * 380),
        showlegend=True,
        margin=dict(
            l=35,
            r=35,
            t=90,
            b=45
        )
    )

    return combined


def find_result_file(results: dict):
    """Locate the JSON result file saved by process.run_full_pipeline."""
    candidates = []
    for key in ("output_file", "result_file", "saved_to"):
        value = results.get(key)
        if value:
            candidate = Path(str(value))
            if candidate.is_file():
                return str(candidate)

    job_id = results.get("job_id")
    if job_id:
        candidate = OUTPUT_DIR / f"results_{job_id}.json"
        if candidate.is_file():
            return str(candidate)

    if OUTPUT_DIR.exists():
        candidates = list(OUTPUT_DIR.glob("results_*.json"))

    if candidates:
        return str(max(candidates, key=lambda item: item.stat().st_mtime))
    return None


def _append_records_table(parts: list, label: str, value):
    """Append list/dict result details as a safe HTML table."""
    if isinstance(value, list) and value:
        parts.append(f"<h5>{html.escape(label)}</h5>")
        parts.append(pd.DataFrame(value).to_html(
            index=False, classes="table table-striped", border=0
        ))
    elif isinstance(value, dict) and value:
        parts.append(f"<h5>{html.escape(label)}</h5>")
        parts.append(format_metrics_table(value))


def format_ml_results(ml_results: list) -> str:
    parts = []
    for m in ml_results:
        alg = m.get("algorithm", "Task")
        typ = m.get("type", "")
        variant = m.get("feature_set")
        heading = alg
        if variant:
            heading += f" ({variant})"
        if typ:
            heading += f" - {typ}"

        if "error" in m:
            parts.append(
                f"<div style='color:#b91c1c;'><strong>{html.escape(heading)}</strong>: "
                f"{html.escape(str(m['error']))}</div>"
            )
            continue

        parts.append(f"<h4>{html.escape(heading)}</h4>")

        if "target" in m:
            parts.append(f"<p><strong>Target:</strong> {html.escape(str(m['target']))}</p>")
        if "feature" in m:
            parts.append(f"<p><strong>Feature:</strong> {html.escape(str(m['feature']))}</p>")
        if "feature_selection" in m:
            parts.append(f"<p><strong>Feature selection:</strong> {html.escape(str(m['feature_selection']))}</p>")
        if "target_encoding" in m:
            parts.append(f"<p><strong>Target encoding:</strong> {html.escape(str(m['target_encoding']))}</p>")

        if "metrics" in m:
            parts.append("<strong>Metrics:</strong>")
            parts.append(format_metrics_table(m["metrics"]))

        if "coefficients" in m:
            parts.append("<strong>Coefficients:</strong>")
            parts.append(format_metrics_table(m["coefficients"]))

        if "silhouette_score" in m:
            parts.append(f"<p><strong>Silhouette Score:</strong> {m['silhouette_score']}</p>")

        if "cluster_distribution" in m:
            df = pd.DataFrame(m["cluster_distribution"])
            parts.append(df.to_html(index=False, classes="table table-striped", border=0))

        for field, label in (
            ("features_used", "Features Used"),
            ("sample_predictions", "Sample Predictions"),
            ("frequent_itemsets", "Frequent Itemsets"),
            ("association_rules", "Association Rules"),
        ):
            if field in m:
                _append_records_table(parts, label, m[field])

        if "note" in m:
            parts.append(f"<p><em>{html.escape(str(m['note']))}</em></p>")

        parts.append("<hr>")

    return "".join(parts) if parts else "<p>No machine learning results.</p>"


def format_performance_results(perf: dict) -> tuple:
    configs = perf.get("configurations", [])
    if not configs:
        err = perf.get("error")
        note = perf.get("note")
        if err:
            return f"<p style='color:#b45309;'><strong>Performance note:</strong> {html.escape(str(err))}</p>", None
        if note:
            return f"<p>{html.escape(str(note))}</p>", None
        return "<p>No performance data.</p>", None

    df = pd.DataFrame(configs)
    x_col = "parallelism_level" if "parallelism_level" in df.columns else "cores"
    display_cols = [c for c in [x_col, "avg_time_sec", "median_time_sec", "speedup", "efficiency_pct"] if c in df.columns]
    table_html = df[display_cols].rename(columns={
        x_col: "Parallelism Level",
        "avg_time_sec": "Avg Time (s)",
        "median_time_sec": "Median Time (s)",
        "speedup": "Speedup",
        "efficiency_pct": "Efficiency (%)"
    }).to_html(index=False, classes="table table-striped", border=0)

    mode = perf.get("mode", "")
    note = perf.get("note", "")
    header = ""
    if mode or note:
        header = (
            f"<p><strong>Mode:</strong> {html.escape(str(mode))}<br>"
            f"<strong>Note:</strong> {html.escape(str(note))}</p>"
        )

    fig = px.line(
        df, x=x_col, y="speedup", markers=True,
        title="Speedup vs Parallelism Level",
        labels={x_col: "Parallelism Level", "speedup": "Speedup"}
    )
    if "ideal_speedup" in df.columns:
        fig.add_scatter(x=df[x_col], y=df["ideal_speedup"], mode="lines", name="Ideal", line=dict(dash="dash"))
    else:
        fig.add_scatter(x=df[x_col], y=df[x_col], mode="lines", name="Ideal (reference)",
                        line=dict(dash="dash", color="gray"))

    return header + table_html, fig


def build_status_text(results: dict) -> str:
    lines = [
        f"Job {results.get('job_id', '')} | Status: {results.get('status', '')} | "
        f"Time: {results.get('end_time', '')} | Duration: {results.get('duration_sec', '')}s"
    ]
    if results.get("target_column"):
        lines.append(f"Target: {results['target_column']}")
    for task in results.get("task_status", []):
        label = task.get("task", "Task")
        if task.get("variant"):
            label += f" ({task['variant']})"
        line = f"[{str(task.get('status', '')).upper()}] {label}"
        if task.get("error"):
            line += f": {task['error']}"
        lines.append(line)
    if results.get("error"):
        lines.append(f"Error: {results['error']}")
    return "\n".join(lines)


def read_job_history() -> str:
    path = OUTPUT_DIR / "job_history.json"
    if not path.exists():
        return "<p>No job history yet. Run an analysis to create one.</p>"

    try:
        history = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(history, list):
            history = []
    except Exception as exc:
        return f"<p style='color:#b91c1c;'>Could not read job history: {html.escape(str(exc))}</p>"

    if not history:
        return "<p>No job history yet. Run an analysis to create one.</p>"

    colors = {
        "completed": "#15803d",
        "completed_with_errors": "#b45309",
        "failed": "#b91c1c",
        "running": "#1d4ed8",
    }

    rows = []
    for item in history:
        status = str(item.get("status", ""))
        color = colors.get(status, "#334155")
        error = item.get("error") or ""
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(item.get('job_id', '')))}</td>"
            f"<td>{html.escape(str(item.get('job_name', '')))}</td>"
            f"<td style='color:{color}; font-weight:600;'>{html.escape(status)}</td>"
            f"<td>{html.escape(str(item.get('start_time') or ''))}</td>"
            f"<td>{html.escape(str(item.get('duration_sec') if item.get('duration_sec') is not None else ''))}</td>"
            f"<td>{html.escape(str(item.get('target_column') or ''))}</td>"
            f"<td>{html.escape(str(item.get('tasks_succeeded', '')))}</td>"
            f"<td>{html.escape(str(item.get('tasks_failed', '')))}</td>"
            f"<td>{html.escape(error[:80])}</td>"
            "</tr>"
        )

    header = (
        "<table style='width:100%; border-collapse:collapse;' border='1' cellpadding='6'>"
        "<thead><tr>"
        "<th>Job ID</th><th>Name</th><th>Status</th><th>Start</th><th>Duration (s)</th>"
        "<th>Target</th><th>OK tasks</th><th>Failed tasks</th><th>Error</th>"
        "</tr></thead><tbody>"
    )
    return header + "".join(rows) + "</tbody></table>"


def _resolve_upload(file_obj):
    if file_obj is None:
        return None
    if isinstance(file_obj, (list, tuple)):
        if not file_obj:
            return None
        file_obj = file_obj[0]
    if isinstance(file_obj, str):
        return file_obj
    name = getattr(file_obj, "name", None)
    return str(name) if name else str(file_obj)


def run_analysis(file_obj, use_cloud, cloud_dataset, target_col, run_perf):
    upload_path = _resolve_upload(file_obj)

    if upload_path:
        input_path = upload_path
    elif use_cloud and cloud_dataset:
        candidate = (DATA_DIR / cloud_dataset).resolve()
        data_root = DATA_DIR.resolve()
        if candidate.parent != data_root or candidate.suffix.lower() not in {
            ".csv", ".json", ".parquet"
        }:
            return (
                "<p style='color:#b91c1c;'>Invalid dataset selection.</p>",
                "", None, "", None, read_job_history(),
                "Error: Invalid dataset selection", None
            )
        input_path = str(candidate)
    else:
        return (
            "<p style='color:#b91c1c;'>Please upload a file or select a dataset.</p>",
            "", None, "", None, read_job_history(),
            "Error: No input selected", None
        )

    target_col = (target_col or "").strip()
    if "=" in target_col:
        target_col = target_col.split("=", 1)[1].strip()
    target_col = target_col.strip().strip('"').strip("'")

    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        spark = get_spark()

        results = run_full_pipeline(
            spark=spark,
            data_path=input_path,
            output_dir=str(OUTPUT_DIR),
            target_column=target_col if target_col else None,
            run_performance=run_perf
        )

        steps = results.get("steps", {})
        load_info = steps.get("load", {})
        info_html = ""

        if "info" in load_info:
            info = load_info["info"]
            info_html += f"<h4>Dataset: {html.escape(Path(input_path).name)}</h4>"
            info_html += (
                f"<p><strong>Rows:</strong> {html.escape(str(info.get('rows', '')))} | "
                f"<strong>Columns:</strong> {html.escape(str(info.get('columns', '')))}</p>"
            )
            if info.get("schema") is not None:
                info_html += "<strong>Schema:</strong>"
                info_html += pd.DataFrame(info["schema"]).to_html(
                    index=False, classes="table table-striped", border=0
                )
            if info.get("preview") is not None:
                info_html += "<strong>Preview (first 100 rows):</strong>"
                info_html += pd.DataFrame(info["preview"]).to_html(
                    index=False, classes="table table-striped", border=0
                )

        if "quality_metrics" in load_info:
            info_html += "<h4>Quality Metrics</h4>"
            info_html += format_metrics_table(load_info["quality_metrics"])

        clean_stats = steps.get("cleaning", {})
        clean_html = "<h4>Cleaning Results</h4>"
        if isinstance(clean_stats, dict):
            clean_html += format_metrics_table({
                key: value for key, value in clean_stats.items()
                if key != "operations_applied"
            })

        analytics = steps.get("analytics", [])
        analytics_html, analytics_charts = format_analytics_results(analytics)
        analytics_plot = combine_analytics_charts(analytics_charts)

        ml_results = steps.get("machine_learning", [])
        ml_html = format_ml_results(ml_results)

        perf = steps.get("performance", {})
        perf_table, perf_chart = format_performance_results(perf)

        stats_html = info_html + "<hr>" + clean_html
        if analytics_html:
            stats_html += "<hr><h3>Analytics Results</h3>" + analytics_html

        if results.get("error"):
            stats_html = (
                f"<p style='color:#b91c1c;'><strong>Error:</strong> "
                f"{html.escape(str(results['error']))}</p>" + stats_html
            )

        if results.get("status") == "completed_with_errors":
            stats_html = (
                "<p style='color:#b45309;'><strong>Some tasks failed.</strong> "
                "See the status panel and Machine Learning tab for details.</p>"
                + stats_html
            )

        result_file = find_result_file(results)

        return (
            stats_html,
            ml_html,
            analytics_plot,
            perf_table,
            perf_chart,
            read_job_history(),
            build_status_text(results),
            result_file
        )

    except Exception as exc:
        import traceback
        return (
            f"<p style='color:#b91c1c;'>Error: {html.escape(str(exc))}</p>"
            f"<pre>{html.escape(traceback.format_exc())}</pre>",
            "", None, "", None, read_job_history(),
            f"Failed: {exc}", None
        )


def list_cloud_datasets():
    if DATA_DIR.exists():
        return [f.name for f in DATA_DIR.iterdir() if f.suffix.lower() in [".csv", ".json", ".parquet"]]
    return []


def create_interface():
    with gr.Blocks(title="Cloud Data Processing") as demo:
        gr.Markdown("""
        # Cloud-Based Parallel Data Processing Service

        Upload a CSV, JSON, or Parquet dataset, run Spark processing,
        inspect analytics and machine-learning results, and review performance.
        """)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Input Dataset")
                file_input = gr.File(
                    label="Upload Dataset (CSV / JSON / Parquet)",
                    file_types=[".csv", ".json", ".parquet"],
                    file_count="single",
                    type="filepath"
                )

                use_cloud = gr.Checkbox(
                    label="Use Dataset from project data folder",
                    value=False
                )
                cloud_dropdown = gr.Dropdown(
                    choices=list_cloud_datasets(),
                    label="Select Dataset",
                    interactive=True,
                    visible=False
                )

                def toggle_cloud(use):
                    choices = list_cloud_datasets() if use else []
                    return gr.update(visible=use, choices=choices, value=None)

                use_cloud.change(
                    fn=toggle_cloud,
                    inputs=use_cloud,
                    outputs=cloud_dropdown
                )

                target_input = gr.Textbox(
                    label="Target Column (for supervised ML)",
                    placeholder="e.g., target (leave empty for auto-detection)"
                )

                run_perf = gr.Checkbox(
                    label="Run Performance Comparison (local parallelism 1/2/4/8)",
                    value=True
                )

                run_btn = gr.Button("Run Analysis", variant="primary", size="lg")
                status_box = gr.Textbox(
                    label="Job Status",
                    interactive=False,
                    lines=8
                )
                download_out = gr.File(
                    label="Download Results (JSON)",
                    interactive=False
                )

            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.TabItem("Statistics & Analytics"):
                        stats_out = gr.HTML()
                        analytics_plot = gr.Plot(label="Analytics Charts")

                    with gr.TabItem("Machine Learning"):
                        ml_out = gr.HTML()

                    with gr.TabItem("Performance"):
                        perf_table = gr.HTML()
                        perf_plot = gr.Plot(label="Performance Chart")

                    with gr.TabItem("Jobs"):
                        refresh_btn = gr.Button("Refresh Job History")
                        jobs_out = gr.HTML(value=read_job_history())

        refresh_btn.click(
            fn=read_job_history,
            inputs=None,
            outputs=jobs_out
        )

        run_btn.click(
            fn=run_analysis,
            inputs=[
                file_input, use_cloud, cloud_dropdown, target_input, run_perf
            ],
            outputs=[
                stats_out, ml_out, analytics_plot, perf_table, perf_plot,
                jobs_out, status_box, download_out
            ]
        )

        gr.Markdown("""
        ---
        **Execution notes**
        - Spark execution mode is determined by `process.create_spark_session`.
        - Dataset files are read from the selected upload or the project data folder.
        - Results and job history are stored in the project output folder.
        - The current performance comparison changes local Spark parallelism settings;
          it does not represent a real multi-node worker cluster.
        - Firebase remains optional and is not required by this interface.
        """)

    return demo


if __name__ == "__main__":
    demo = create_interface()
    demo.launch(
        share=True,
        server_name="127.0.0.1",
        server_port=7861,
        quiet=False
    )
