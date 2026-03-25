from langchain_core.messages import HumanMessage, SystemMessage
from services.llm_service import get_llm


ROUTER_SYSTEM_PROMPT = """You are a query router for a Jira analytics system.

Given a user query, classify it into ONE of these categories:
- sprint_analytics
- work_distribution
- delivery_efficiency
- quality_predictive
- managerial_summary
- general

Respond with ONLY the category name, nothing else.
"""


def route_query(query: str) -> str:
    """
    Classifies the user query into a routing category.
    """

    llm = get_llm(temperature=0)

    messages = [
        SystemMessage(content=ROUTER_SYSTEM_PROMPT),
        HumanMessage(content=query),
    ]

    try:
        response = llm.invoke(messages)
        category = (response.content or "").strip().lower()
    except Exception as e:
        print(f"[Router Error] {e}")
        return "general"

    valid_categories = {
        "sprint_analytics",
        "work_distribution",
        "delivery_efficiency",
        "quality_predictive",
        "managerial_summary",
        "general",
    }

    if category not in valid_categories:
        return "general"

    return category