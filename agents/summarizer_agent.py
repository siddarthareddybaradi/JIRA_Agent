from langchain_core.messages import HumanMessage, SystemMessage
from services.llm_service import get_llm


SUMMARIZER_SYSTEM_PROMPT = """You are a helpful Jira assistant summarizing analytics results.

Given a user query, the analysis metrics, and whether a chart was generated,
produce a clean, concise natural-language answer.

Guidelines:
- Start with a direct answer
- Include key metrics
- Mention chart if available ("See the chart above")
- Keep under 200 words
- Use bullet points when helpful
- Do not invent data
"""


def summarize(query: str, analysis: str, chart_path: str | None) -> str:
    llm = get_llm(temperature=0.1)

    chart_note = (
        "A chart has been generated to visualize this data."
        if chart_path else
        "No chart was generated."
    )

    messages = [
        SystemMessage(content=SUMMARIZER_SYSTEM_PROMPT),
        HumanMessage(content=f"""
User query: {query}

Analysis:
{analysis}

Chart status: {chart_note}
"""),
    ]

    try:
        response = llm.invoke(messages)
        return (response.content or "").strip()
    except Exception as e:
        print(f"[Summarizer Error] {e}")
        return "Failed to generate summary."