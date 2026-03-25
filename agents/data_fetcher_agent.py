from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from services.llm_service import get_llm


def _build_prompt():
    return ChatPromptTemplate.from_messages([
        ("system", """You are a Jira data fetching agent.

Your ONLY job is to retrieve raw data from Jira tools.

Rules:
- DO NOT analyze or summarize
- ONLY call tools and return raw results
- Choose the most relevant tool based on the query
"""),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}")
    ])


async def fetch_jira_data(query: str, tools: list) -> str:
    """
    Uses modern LangChain tool-calling agent (v0.2+)
    """

    llm = get_llm(temperature=0)

    if not tools:
        return "No tools available from MCP server."

    try:
        prompt = _build_prompt()

        agent = create_tool_calling_agent(
            llm=llm,
            tools=tools,
            prompt=prompt,
        )

        executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
        )

        result = await executor.ainvoke({"input": query})

        return result.get("output", "No data retrieved.")

    except Exception as e:
        print(f"[Fetcher Error] {e}")
        return f"Error fetching data: {str(e)}"