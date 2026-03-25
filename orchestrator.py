"""
LangGraph orchestrator — wires all agents into a stateful pipeline.

Flow:
  user query

  router_agent      (classifies intent)
      
  data_fetcher_agent (calls Jira MCP tools)
      
  analyst_agent      (computes metrics)
      
  visualization_agent (renders chart if needed)
      
  summarizer_agent   (produces final answer)
"""

import asyncio
from typing import TypedDict, Optional

from langgraph.graph import StateGraph, END
from dotenv import load_dotenv

from agents.router_agent import route_query
from agents.data_fetcher_agent import fetch_jira_data
from agents.analyst_agent import analyse_data
from agents.visualization_agent import generate_chart
from agents.summarizer_agent import summarize
from services.mcp_client import get_mcp_client

load_dotenv()


#state schema

class AgentState(TypedDict):
    query: str
    category: str
    raw_data: str
    analysis: str
    chart_path: Optional[str]
    final_answer: str
    tools: list        



def router_node(state: AgentState) -> AgentState:
    category = route_query(state["query"])
    print(f"[Router] Category: {category}")
    return {**state, "category": category}


async def fetcher_node(state: AgentState) -> AgentState:
    raw = await fetch_jira_data(state["query"], state["tools"])
    print(f"[Fetcher] Raw data length: {len(raw)} chars")
    return {**state, "raw_data": raw}


def analyst_node(state: AgentState) -> AgentState:
    analysis = analyse_data(state["raw_data"], state["query"], state["category"])
    print(f"[Analyst] Analysis:\n{analysis[:300]}...")
    return {**state, "analysis": analysis}


def viz_node(state: AgentState) -> AgentState:
    chart_path = generate_chart(state["analysis"], state["query"])
    if chart_path:
        print(f"[Viz] Chart saved: {chart_path}")
    else:
        print("[Viz] No chart generated.")
    return {**state, "chart_path": chart_path}


def summarizer_node(state: AgentState) -> AgentState:
    answer = summarize(state["query"], state["analysis"], state["chart_path"])
    return {**state, "final_answer": answer}



def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("fetcher", fetcher_node)
    graph.add_node("analyst", analyst_node)
    graph.add_node("visualizer", viz_node)
    graph.add_node("summarizer", summarizer_node)

    graph.set_entry_point("router")
    graph.add_edge("router", "fetcher")
    graph.add_edge("fetcher", "analyst")
    graph.add_edge("analyst", "visualizer")
    graph.add_edge("visualizer", "summarizer")
    graph.add_edge("summarizer", END)

    return graph.compile()

#main runner

async def run_pipeline(query: str) -> dict:
    """
    Runs the full multi-agent pipeline for a given user query.
    Returns a dict with keys: query, category, final_answer, chart_path.
    """
    client = get_mcp_client()

    try:
        tools = await client.get_tools()
        if not tools:
            return {"error": "No tools found from Jira MCP server."}

        initial_state: AgentState = {
            "query": query,
            "category": "",
            "raw_data": "",
            "analysis": "",
            "chart_path": None,
            "final_answer": "",
            "tools": tools,
        }

        graph = build_graph()
        result = await graph.ainvoke(initial_state)

        return {
            "query": result["query"],
            "category": result["category"],
            "final_answer": result["final_answer"],
            "chart_path": result.get("chart_path"),
        }

    finally:
        try:
            await client.close()
        except Exception:
            pass




if __name__ == "__main__":
    import sys
    query = " ".join(sys.argv[1:]) or "Show sprint velocity trends for the last 5 sprints"
    result = asyncio.run(run_pipeline(query))
    print("\n" + "=" * 60)
    print(f"Query    : {result['query']}")
    print(f"Category : {result.get('category', 'N/A')}")
    print(f"Answer   :\n{result.get('final_answer', result.get('error', 'No answer'))}")
    if result.get("chart_path"):
        print(f"Chart    : {result['chart_path']}")
