from langchain_core.messages import HumanMessage, SystemMessage
from services.llm_service import get_llm


ANALYST_SYSTEM_PROMPT = """You are a Jira analytics expert.

Given raw Jira data and the original user query, compute and extract the relevant metrics.

For sprint analytics: calculate velocity, spillover ratio, completion rate.
For work distribution: count issues/points per developer, identify top contributors.
For delivery efficiency: compute cycle times, flag overdue epics.
For quality/predictive: identify risky stories, count bugs per module.
For managerial summaries: aggregate totals, group by team/project.

Return a structured analysis with:
1. Key metrics
2. Observations
3. NEEDS_CHART=true or NEEDS_CHART=false

Be concise and factual. Do not invent data.
"""


def analyse_data(raw_data: str, query: str, category: str) -> str:
    llm = get_llm(temperature=0)

    messages = [
        SystemMessage(content=ANALYST_SYSTEM_PROMPT),
        HumanMessage(content=f"""
Category: {category}
Original query: {query}

Raw data:
{raw_data}
"""),
    ]

    try:
        response = llm.invoke(messages)
        return (response.content or "").strip()
    except Exception as e:
        print(f"[Analyst Error] {e}")
        return "Analysis failed due to an internal error."