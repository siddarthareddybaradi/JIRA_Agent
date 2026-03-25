"""
Streamlit UI for the Jira AI Agent.
"""

import asyncio
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
from dotenv import load_dotenv
from orchestrator import run_pipeline

load_dotenv()

st.set_page_config(
    page_title="Jira AI Agent",
    page_icon="",
    layout="wide",
)

st.title("Jira AI Agent")
st.caption("Ask natural-language questions about your Jira projects and sprints.")


query = st.text_input(
    "Ask a question about Jira projects",
    value=st.session_state.get("query_input", ""),
    placeholder="e.g. Show sprint velocity trends for the last 5 sprints",
    key="query_input",
)

run_btn = st.button("Run", type="primary", disabled=not query.strip())


if run_btn and query.strip():
    with st.spinner("Running multi-agent pipeline…"):
        try:
            result = asyncio.run(run_pipeline(query.strip()))
        except Exception as e:
            st.error(f"Pipeline error: {e}")
            st.stop()

    if "error" in result:
        st.error(result["error"])
        st.stop()

    
    cat = result.get("category", "general")
    cat_colors = {
        "sprint_analytics": "",
        "work_distribution": "",
        "delivery_efficiency": "",
        "quality_predictive": "",
        "managerial_summary": "",
        "general": "",
    }
    st.markdown(f"**Category detected:** {cat_colors.get(cat, '')} `{cat}`")

    
    if result.get("chart_path") and os.path.exists(result["chart_path"]):
        st.subheader("Visualization")
        st.image(result["chart_path"], use_column_width=True)

    
    st.subheader("Answer")
    st.markdown(result.get("final_answer", "No answer returned."))

    
    with st.expander("Debug — full pipeline state"):
        st.json({k: v for k, v in result.items() if k != "chart_path"})
