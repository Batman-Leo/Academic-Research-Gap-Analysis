"""LangGraph StateGraph — wires six agent nodes into the academic pipeline.

Graph topology:

    START
      │
      ▼
  orchestrator ──(error)──────────────────────► END
      │
      ▼ next_agent = "search_agent"
  search_agent
      │
      ▼
  fetcher_agent
      │
      ▼
  parser_agent
      │
      ▼
  gap_analyzer ──(error / no ANTHROPIC_KEY)───► END
      │
      ▼
   reporter
      │
      ▼
     END

LLM is called in exactly two nodes: orchestrator and gap_analyzer.
All other nodes are deterministic code.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.agents.fetcher_agent import fetcher_node
from src.agents.gap_analyzer import gap_analyzer_node
from src.agents.orchestrator import orchestrator_node
from src.agents.parser_agent import parser_node
from src.agents.reporter import reporter_node
from src.agents.search_agent import search_node
from src.graph.state import AcademicAgentState


def _route_orchestrator(state: AcademicAgentState) -> str:
    if state.get("error"):
        return "__end__"
    return state.get("next_agent", "search_agent")


def _route_gap_analyzer(state: AcademicAgentState) -> str:
    if state.get("error"):
        return "__end__"
    return state.get("next_agent", "reporter")


def build_graph() -> StateGraph:
    """Construct and compile the academic research gap analysis graph."""
    builder = StateGraph(AcademicAgentState)

    builder.add_node("orchestrator", orchestrator_node)
    builder.add_node("search_agent", search_node)
    builder.add_node("fetcher_agent", fetcher_node)
    builder.add_node("parser_agent", parser_node)
    builder.add_node("gap_analyzer", gap_analyzer_node)
    builder.add_node("reporter", reporter_node)

    builder.add_edge(START, "orchestrator")

    builder.add_conditional_edges(
        "orchestrator",
        _route_orchestrator,
        {"search_agent": "search_agent", "__end__": END},
    )

    builder.add_edge("search_agent", "fetcher_agent")
    builder.add_edge("fetcher_agent", "parser_agent")
    builder.add_edge("parser_agent", "gap_analyzer")

    builder.add_conditional_edges(
        "gap_analyzer",
        _route_gap_analyzer,
        {"reporter": "reporter", "__end__": END},
    )

    builder.add_edge("reporter", END)

    return builder.compile()


graph = build_graph()
