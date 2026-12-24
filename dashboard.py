"""
dashboard.py - Streamlit accident monitoring dashboard.

Run either way:
    python dashboard.py            (auto-launches streamlit)
    streamlit run dashboard.py

Shows: KPI stats, accidents-per-day chart, records table, evidence
image gallery, and live log viewer.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _running_in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


def render() -> None:
    import pandas as pd
    import plotly.express as px
    import streamlit as st

    from config import CONFIG
    from src.database import Database

    st.set_page_config(page_title="Accident Detection Dashboard",
                       page_icon="🚨", layout="wide")
    st.title("🚨 Real-Time Accident Detection - Dashboard")
    st.caption("YOLO + OpenCV accident monitoring | data refreshes on reload")

    CONFIG.ensure_folders()
    db = Database()
    records = db.all_accidents()
    df = pd.DataFrame(records)

    # ---- KPI row -----------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total accidents", len(df))
    today = pd.Timestamp.now().strftime("%Y-%m-%d")
    todays = int(df["timestamp"].str.startswith(today).sum()) if len(df) else 0
    c2.metric("Today", todays)
    alerts_sent = int(((df.get("alert_email", 0) == 1) |
                       (df.get("alert_sms", 0) == 1)).sum()) if len(df) else 0
    c3.metric("Alerts dispatched", alerts_sent)
    avg_conf = f"{df['confidence'].mean():.0%}" if len(df) else "-"
    c4.metric("Avg confidence", avg_conf)

    if df.empty:
        st.info("No accidents recorded yet. Run the system first:  "
                "`python main.py`")
        return

    # ---- Chart -------------------------------------------------------
    st.subheader("Accidents per day")
    daily = (df.assign(day=df["timestamp"].str[:10])
               .groupby("day").size().reset_index(name="accidents"))
    st.plotly_chart(px.bar(daily, x="day", y="accidents"),
                    use_container_width=True)

    # ---- Records table ----------------------------------------------
    st.subheader("Accident records")
    show_cols = [c for c in ("id", "timestamp", "camera_name", "address",
                             "confidence", "score", "reasons", "alert_mode")
                 if c in df.columns]
    st.dataframe(df[show_cols], use_container_width=True, hide_index=True)

    # ---- Evidence gallery -------------------------------------------
    st.subheader("Evidence gallery")
    cols = st.columns(4)
    shown = 0
    for rec in records[:12]:
        img = rec.get("image_path")
        if img and Path(img).exists():
            with cols[shown % 4]:
                st.image(img, caption=f"#{rec['id']} {rec['timestamp']}",
                         use_container_width=True)
            shown += 1
    if not shown:
        st.caption("No evidence images found on disk yet.")

    # ---- Logs --------------------------------------------------------
    st.subheader("Recent logs")
    tab1, tab2, tab3 = st.tabs(["application.log", "alerts.log", "error.log"])
    for tab, name in ((tab1, "application.log"), (tab2, "alerts.log"),
                      (tab3, "error.log")):
        with tab:
            log_file = CONFIG.resolve("logs") / name
            if log_file.exists():
                lines = log_file.read_text(encoding="utf-8",
                                           errors="ignore").splitlines()
                st.code("\n".join(lines[-40:]) or "(empty)")
            else:
                st.caption("Log file not created yet.")


if __name__ == "__main__" and not _running_in_streamlit():
    # Allow plain `python dashboard.py` per project requirements
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run",
                              str(Path(__file__).resolve())]))
else:
    render()
