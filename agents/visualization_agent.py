import os
import json
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from langchain_core.messages import HumanMessage, SystemMessage
from services.llm_service import get_llm


CHART_SYSTEM_PROMPT = """You are a data visualization expert.

Given analysis text containing metrics, extract the data and return a JSON object
describing the best chart to render.

Return ONLY valid JSON with this structure:
{
  "chart_type": "bar" | "line" | "pie" | "burndown" | "none",
  "title": "Chart title",
  "x_label": "X axis label",
  "y_label": "Y axis label",
  "labels": ["label1", "label2"],
  "values": [10, 20],
  "series": [
    {"name": "Series A", "values": [1, 2]},
    {"name": "Series B", "values": [3, 4]}
  ]
}

Rules:
- Use "series" ONLY for multi-line charts
- Use "labels" + "values" for bar/pie
- If no numeric data → return {"chart_type": "none"}
"""


OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


def _save_chart(fig: plt.Figure, filename: str) -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return path




def _render_bar(spec: dict) -> str:
    fig, ax = plt.subplots(figsize=(9, 5))

    labels = spec.get("labels", [])
    values = spec.get("values", [])

    if not labels or not values:
        return None

    bars = ax.bar(labels, values, color="#7F77DD", edgecolor="#534AB7", linewidth=0.6)

    ax.set_title(spec.get("title", ""), fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(spec.get("x_label", ""), fontsize=11)
    ax.set_ylabel(spec.get("y_label", ""), fontsize=11)

    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            str(int(height)),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    return _save_chart(fig, "bar_chart.png")


def _render_line(spec: dict) -> str:
    fig, ax = plt.subplots(figsize=(9, 5))

    labels = spec.get("labels", [])
    colors = ["#7F77DD", "#1D9E75", "#EF9F27", "#E24B4A", "#D4537E"]

    if not labels:
        return None

    if "series" in spec and spec["series"]:
        for i, s in enumerate(spec["series"]):
            ax.plot(
                labels,
                s.get("values", []),
                marker="o",
                label=s.get("name", f"Series {i+1}"),
                color=colors[i % len(colors)],
                linewidth=2,
            )
        ax.legend()
    else:
        ax.plot(
            labels,
            spec.get("values", []),
            marker="o",
            color=colors[0],
            linewidth=2,
        )

    ax.set_title(spec.get("title", ""), fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(spec.get("x_label", ""), fontsize=11)
    ax.set_ylabel(spec.get("y_label", ""), fontsize=11)

    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    return _save_chart(fig, "line_chart.png")


def _render_pie(spec: dict) -> str:
    fig, ax = plt.subplots(figsize=(7, 7))

    labels = spec.get("labels", [])
    values = spec.get("values", [])

    if not labels or not values:
        return None

    colors = ["#7F77DD", "#1D9E75", "#EF9F27", "#E24B4A", "#3B8BD4", "#D4537E"]

    ax.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        colors=colors[: len(values)],
        startangle=140,
    )

    ax.set_title(spec.get("title", ""), fontsize=14, fontweight="bold", pad=12)

    fig.tight_layout()
    return _save_chart(fig, "pie_chart.png")


def _render_burndown(spec: dict) -> str:
    fig, ax = plt.subplots(figsize=(9, 5))

    labels = spec.get("labels", [])

    if not labels:
        return None

    if "series" in spec:
        ideal = next((s for s in spec["series"] if "ideal" in s.get("name", "").lower()), None)
        actual = next((s for s in spec["series"] if "actual" in s.get("name", "").lower()), None)

        if ideal:
            ax.plot(labels, ideal.get("values", []), "--", color="#1D9E75", label="Ideal", linewidth=1.5)

        if actual:
            ax.plot(labels, actual.get("values", []), "-o", color="#E24B4A", label="Actual", linewidth=2)

    ax.set_title(spec.get("title", "Sprint Burndown"), fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(spec.get("x_label", "Day"), fontsize=11)
    ax.set_ylabel(spec.get("y_label", "Story points remaining"), fontsize=11)

    ax.legend()
    ax.grid(linestyle="--", alpha=0.4)

    fig.tight_layout()
    return _save_chart(fig, "burndown_chart.png")




def generate_chart(analysis: str, query: str) -> str | None:
    """
    Parses analysis and renders chart if needed.
    """

    
    if "needs_chart=false" in analysis.lower():
        return None

    llm = get_llm(temperature=0)

    messages = [
        SystemMessage(content=CHART_SYSTEM_PROMPT),
        HumanMessage(content=f"Query: {query}\n\nAnalysis:\n{analysis}"),
    ]

    try:
        response = llm.invoke(messages)
        raw = (response.content or "").strip()
    except Exception as e:
        print(f"[Viz LLM Error] {e}")
        return None

    
    raw = re.sub(r"^```[a-z]*\n?", "", raw).rstrip("`").strip()

    try:
        spec = json.loads(raw)
    except json.JSONDecodeError:
        print("[Viz Error] Invalid JSON from LLM")
        return None

    chart_type = spec.get("chart_type", "none")

    try:
        if chart_type == "bar":
            return _render_bar(spec)
        elif chart_type == "line":
            return _render_line(spec)
        elif chart_type == "pie":
            return _render_pie(spec)
        elif chart_type == "burndown":
            return _render_burndown(spec)
        else:
            return None
    except Exception as e:
        print(f"[Viz Render Error] {e}")
        return None