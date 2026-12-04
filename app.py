"""Streamlit dashboard for live OS telemetry and PAD-Sim evaluation."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from api_client import APIError, BASE_URL, request

COLORS = ["#64e1cb", "#9086ff", "#6eb8ff", "#f5bd68", "#fb819b", "#9fe177"]
RESOURCE_LABELS = {"cpu": "CPU (%)", "ram": "RAM (%)", "threads": "Threads",
                   "disk_read": "Disk read (MB/s)", "disk_write": "Disk write (MB/s)"}
st.set_page_config(page_title="Process Anomaly Monitor", page_icon="◉", layout="wide")
st.markdown("""
<style>
.main .block-container, [data-testid="stMainBlockContainer"] {max-width: 1440px; padding-top: 2.5rem;}
[data-testid="stMetric"] {background:#131e2e; border:1px solid #263751;
    border-radius:12px; padding:1rem;}
[data-testid="stSidebar"] {border-right:1px solid #263751;}
h1 {letter-spacing:-.045em;}
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=60, show_spinner=False)
def artifact(name):
    try:
        result = request(f"evaluation/{name}")
    except APIError as error:
        if error.status == 404:
            return pd.DataFrame()
        raise
    return pd.DataFrame(result["records"], columns=result["columns"])


def download(frame, filename, label="Export CSV"):
    st.download_button(label, frame.to_csv(index=False).encode(), filename, "text/csv", on_click="ignore")


def chart(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor="#101827", plot_bgcolor="#101827",
                      margin=dict(l=25, r=25, t=30, b=35), legend_title_text="")
    st.plotly_chart(fig, width="stretch", theme=None)


def format_number(value, unit=""):
    return f"{value:,.1f}{unit}" if value is not None else "—"


def live():
    st.header("Live process monitoring")
    st.caption("Anomaly alerts use a model trained on PAD-Sim v1. Process classes are inferred from executable names.")
    refresh = st.toggle("Auto-refresh", value=True)
    seconds = st.selectbox("Refresh interval", [2, 5, 10, 30], index=1)

    @st.fragment(run_every=seconds if refresh else None)
    def process_view():
        if not refresh:
            st.button("Refresh snapshot")
        try:
            snapshot = request("live")
        except APIError as error:
            st.error(str(error))
            return
        rows = pd.DataFrame(snapshot["processes"], columns=[
            "pid", "name", "process_class", *RESOURCE_LABELS, "anomaly_score", "status"
        ])
        for key in [*RESOURCE_LABELS, "anomaly_score"]:
            rows[key] = pd.to_numeric(rows[key], errors="coerce")
        host = snapshot["host"]
        threshold = snapshot["threshold"]
        if threshold is None:
            st.info("Live telemetry is available. Alerts appear when the backend loads a trained model.")
        metrics = st.columns(5)
        metrics[0].metric("Host CPU", format_number(host["cpu"], "%"))
        metrics[1].metric("Host RAM", format_number(host["ram"], "%"))
        metrics[2].metric("Observed threads", f"{host['threads']:,}")
        metrics[3].metric("Readable processes", host["process_count"])
        metrics[4].metric("Anomaly alerts", host["alerts"] if host["alerts"] is not None else "—")
        stamp = pd.Timestamp(host["timestamp"]).tz_convert("Asia/Kolkata")
        st.caption(f"Sampled {stamp:%H:%M:%S %Z} · Disk I/O available for {host['readable_io']} processes. "
                   "CPU and I/O rates need two samples.")
        options = st.columns(3)
        search = options[0].text_input("Find process or PID").strip().lower()
        classes = options[1].multiselect("Process class", sorted(rows.process_class.unique()))
        only_alerts = options[2].toggle("Alerts only")
        view = rows
        if search:
            view = view[view.name.str.lower().str.contains(search, regex=False)
                        | view.pid.astype(str).str.contains(search, regex=False)]
        if classes:
            view = view[view.process_class.isin(classes)]
        if only_alerts:
            view = view[view.status == "Alert"]
        if host["alerts"]:
            st.warning(f"{host['alerts']} live processes met the synthetic model’s alert threshold.")
        chart_options = {"anomaly_score": "Anomaly score", **RESOURCE_LABELS}
        selected = st.selectbox("Rank processes by", list(chart_options), format_func=chart_options.get)
        scored = view.dropna(subset=[selected]).nlargest(12, selected).copy()
        if not scored.empty:
            scored["process"] = scored.name + " · " + scored.pid.astype(str)
            fig = px.bar(scored.sort_values(selected), x=selected, y="process",
                         color="status", orientation="h", labels={selected: chart_options[selected], "process": ""},
                         color_discrete_map={"Alert": "#fb819b", "Below threshold": "#64e1cb", "Awaiting CPU sample": "#6eb8ff", "Model unavailable": "#9086ff"}, height=360)
            if selected == "anomaly_score" and threshold is not None:
                fig.add_vline(x=threshold, line_dash="dot", line_color="#e4e9f0")
            chart(fig)
        st.dataframe(view.sort_values("anomaly_score", ascending=False), hide_index=True, width="stretch",
                     column_config={key: st.column_config.NumberColumn(label, format="%.2f")
                                    for key, label in RESOURCE_LABELS.items()})
        download(view.assign(timestamp=host["timestamp"]), "live_processes.csv", "Export filtered processes")

    process_view()


def historical():
    st.header("Historical resource analytics")
    st.caption("Persistent host snapshots collected while Live monitoring is active.")
    options = {"Last hour": 1, "Last 24 hours": 24, "Last 7 days": 168}
    hours = options[st.selectbox("Time range", options)]
    frame = pd.DataFrame(request(f"history?hours={hours}")["records"])
    if frame.empty:
        st.info("History will appear after the live monitor records two snapshots.")
        return
    display = frame.copy()
    display["timestamp"] = pd.to_datetime(display.timestamp, utc=True, format="ISO8601").dt.tz_convert("Asia/Kolkata")
    choices = {**RESOURCE_LABELS, "process_count": "Processes", "alerts": "Alerts"}
    labels = list(choices.values())
    choice = st.selectbox("Resource", labels)
    key = next(k for k, label in choices.items() if label == choice)
    chart(px.line(display, x="timestamp", y=key, markers=len(display) < 25,
                  labels={"timestamp": "Sample time (IST)", key: choice}, color_discrete_sequence=COLORS))
    st.dataframe(display.tail(100).iloc[::-1], hide_index=True, width="stretch")
    download(frame, "live_host_history.csv", "Export history")


def research():
    st.header("Synthetic model evaluation")
    metrics = artifact("metrics")
    if metrics.empty:
        st.info("Evaluation will appear once the first benchmark partition completes.")
        return
    st.caption(f"PAD-Sim v1 · {metrics.seed.nunique()} completed stratified partitions · PR-AUC uses average precision.")
    comparison, ablation, robustness, shap_tab, dataset_tab = st.tabs(
        ["Comparison", "Ablation", "Robustness", "Tree SHAP", "PAD-Sim v1"])
    with comparison:
        means = metrics.groupby("model", as_index=False)[["pr_auc", "roc_auc", "f1", "precision", "recall", "mcc"]].mean()
        st.dataframe(means.sort_values("pr_auc", ascending=False), hide_index=True, width="stretch")
        curves = artifact("curves")
        if not curves.empty:
            kind = st.radio("Curve · seed 0", curves.curve.unique(), horizontal=True, key="evaluation_curve")
            x, y = ("Recall", "Precision") if kind == "Precision–recall" else ("False-positive rate", "True-positive rate")
            fig = px.line(curves[curves.curve == kind], x="x", y="y", color="model", labels={"x": x, "y": y},
                          color_discrete_sequence=COLORS)
            chart(fig)
        confusion = artifact("confusion")
        left, right = st.columns(2)
        name = left.selectbox("Confusion matrix model", means.model)
        seed = right.selectbox("Test partition seed", sorted(metrics.seed.unique()))
        matrix = confusion[(confusion.model == name) & (confusion.seed == seed)]
        values = matrix.pivot(index="actual", columns="predicted", values="count").to_numpy()
        fig = go.Figure(go.Heatmap(z=values, x=["Normal", "Anomalous"], y=["Normal", "Anomalous"],
                                   colorscale="Teal", texttemplate="%{z}"))
        fig.update_xaxes(title="Predicted")
        fig.update_yaxes(title="Actual", autorange="reversed")
        chart(fig)
        with st.expander("Confidence intervals, paired tests and fault recall"):
            for filename in ("summary", "significance", "ranks", "fault_recall", "tuning"):
                frame = artifact(filename)
                if not frame.empty:
                    st.subheader(filename.replace("_", " ").title())
                    st.dataframe(frame, hide_index=True, width="stretch")
        with st.expander("Training and inference time"):
            cost_columns = ["fit_seconds", "inference_ms_per_1000"]
            timings = metrics.groupby("model", as_index=False)[cost_columns].mean()
            st.dataframe(timings, hide_index=True, width="stretch", column_config={
                "fit_seconds": st.column_config.NumberColumn("Mean fit time (s)", format="%.3f"),
                "inference_ms_per_1000": st.column_config.NumberColumn(
                    "Mean inference time per 1,000 rows (ms)", format="%.3f")
            })
        download(metrics, "synthetic_metrics.csv", "Export per-seed metrics")
    with ablation:
        data = artifact("ablation")
        st.caption("C1 class deviations · C2 Isolation Forest · C3 Mahalanobis distance")
        summary = data.groupby("variant", as_index=False).pr_auc.agg(["mean", "std"]).reset_index(drop=True)
        chart(px.bar(summary.sort_values("mean"), x="mean", y="variant", error_x="std",
                     labels={"mean": "Mean PR-AUC", "variant": "Feature groups"}, color_discrete_sequence=COLORS))
        download(data, "synthetic_ablation.csv")
    with robustness:
        data = artifact("robustness")
        if data.empty:
            st.info("Robustness requires a benchmark run with stress testing enabled.")
        else:
            picked = st.multiselect("Models", means.model, default=list(means.model))
            filtered = data[data.model.isin(picked)]
            summary = filtered.groupby(["model", "condition"], as_index=False).pr_auc.mean()
            chart(px.bar(summary, x="condition", y="pr_auc", color="model", barmode="group",
                         labels={"condition": "Stress condition", "pr_auc": "Mean PR-AUC"}, color_discrete_sequence=COLORS))
            download(data, "synthetic_robustness.csv")
    with shap_tab:
        data = artifact("shap")
        st.caption("Tree SHAP on 2,000 seed-0 test rows. Contributions are measured in model log-odds.")
        if not data.empty:
            contributions = artifact("shap_values")
            features = artifact("shap_feature_values")
            display = st.radio("SHAP view", ["Global importance", "Contribution distribution"], horizontal=True, key="shap_view")
            if display == "Global importance":
                chart(px.bar(data.sort_values("mean_abs_shap"), x="mean_abs_shap", y="feature",
                             labels={"mean_abs_shap": "Mean |Tree SHAP|", "feature": ""},
                             color_discrete_sequence=COLORS, height=640))
            elif not features.empty:
                names = data.feature.head(10).iloc[::-1].tolist()
                jitter = np.random.default_rng(0)
                points = pd.concat([
                    pd.DataFrame({"contribution": contributions[name],
                                  "row": index + jitter.uniform(-.23, .23, len(contributions)),
                                  "feature": name, "value": features[name],
                                  "percentile": 100 * features[name].rank(pct=True)})
                    for index, name in enumerate(names)
                ], ignore_index=True)
                fig = px.scatter(points, x="contribution", y="row", color="percentile",
                                 hover_data={"row": False, "feature": True, "value": ":.3f"},
                                 labels={"contribution": "Tree SHAP contribution", "percentile": "Feature percentile"},
                                 color_continuous_scale="Tealrose", height=500)
                fig.update_traces(marker=dict(size=4, opacity=.6))
                fig.update_yaxes(title=None, tickmode="array", tickvals=list(range(len(names))), ticktext=names)
                fig.add_vline(x=0, line_dash="dot", line_color="#e4e9f0")
                chart(fig)
            download(contributions, "synthetic_shap_values.csv")
    with dataset_tab:
        data = artifact("pad_sim")
        counts = st.columns(3)
        counts[0].metric("Clean samples", f"{len(data):,}")
        counts[1].metric("Injected anomalies", f"{data.label.sum():,}")
        counts[2].metric("Anomaly rate", f"{data.label.mean():.2%}")
        groups = (data.assign(target=data.label.map({0: "Normal", 1: "Anomalous"}))
                  .groupby(["process_class", "target"], as_index=False).size())
        chart(px.bar(groups, x="process_class", y="size", color="target", barmode="group",
                     labels={"size": "Samples", "process_class": "Process class"}, color_discrete_sequence=COLORS))
        fault_counts = data.loc[data.label == 1, "anomaly_type"].value_counts().rename_axis("fault").reset_index()
        chart(px.bar(fault_counts.sort_values("count"), x="count", y="fault",
                     labels={"count": "Samples", "fault": "Injected fault"}, color_discrete_sequence=COLORS))
        st.dataframe(data.head(100), hide_index=True, width="stretch")
        download(data, "pad_sim_v1.csv", "Export all PAD-Sim samples")


def scoring_demo():
    st.header("Model scoring demo")
    st.caption("Try a manual reading against the trained PAD-Sim model. Demo readings are separate from live monitoring history.")
    examples = {
        "Normal database workload": (18, 9, 60, 6, 5),
        "Database resource spike": (98, 28, 215, 46, 31),
    }
    preset = st.selectbox("Example reading", list(examples))
    with st.form(f"score_form_{preset}"):
        reading = {"process_class": st.selectbox("Process class", [
            "database", "idle service", "web server", "build compiler", "browser", "batch analytics",
        ])}
        for column, (key, baseline) in zip(st.columns(5), zip(RESOURCE_LABELS, examples[preset])):
            reading[key] = column.number_input(
                RESOURCE_LABELS[key], min_value=0, value=baseline,
                max_value=100 if key == "ram" else None,
            )
        submitted = st.form_submit_button("Score reading")
    if submitted:
        result = request("score", {"readings": [reading]})
        prediction = result["predictions"][0]
        first, second, third = st.columns(3)
        first.metric("Model score", f"{prediction['score']:.3f}")
        second.metric("Alert threshold", f"{result['threshold']:.3f}")
        third.metric("Classification", "Alert" if prediction["alert"] else "Below threshold")


st.title("Intelligent Process Anomaly Detection & Resource Analytics")
st.sidebar.header("Process Analytics")
page = st.sidebar.radio("Workspace", ["Live monitoring", "History", "Synthetic evaluation", "Scoring demo"])
st.sidebar.link_button("Open API docs", f"{BASE_URL}/docs")
pages = {"Live monitoring": live, "History": historical,
         "Synthetic evaluation": research, "Scoring demo": scoring_demo}
try:
    pages[page]()
except APIError as error:
    st.error(str(error))
