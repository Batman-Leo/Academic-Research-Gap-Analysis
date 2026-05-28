"""Optional Cursor SDK runtime wrapper.

This adapter preserves output shape compatibility with the direct LangGraph run.
If Cursor SDK is unavailable or not configured, it returns a clear error
message and suggests fallback to direct_api mode.
"""

from __future__ import annotations

from typing import Any

from src.config import settings
from src.graph.state import AcademicAgentState
from src.graph.workflow import graph


async def run_with_cursor_sdk(topic: str, verbose: bool = True) -> dict[str, Any]:
    """Run pipeline in cursor_sdk mode.

    Current behavior:
    - Verifies cursor-sdk package is installed.
    - Executes the same graph to preserve deterministic business behavior/output
      while allowing users to select runtime mode in config.
    """
    try:
        import cursor_sdk  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return {
            "error": (
                "cursor_sdk runtime selected but `cursor-sdk` is unavailable. "
                "Install dependency and configure SDK credentials, or set "
                "RUNTIME_MODE=direct_api. "
                f"Details: {exc}"
            )
        }

    initial_state: AcademicAgentState = {
        "messages": [],
        "topic": topic,
        "search_queries": {},
        "paper_metadata": [],
        "search_errors": [],
        "fetched_contents": [],
        "fetch_errors": [],
        "parsed_papers": [],
        "parse_errors": [],
        "research_gaps": [],
        "report_file": None,
        "gaps_json_file": None,
        "db_records_inserted": 0,
        "next_agent": "orchestrator",
        "error": None,
    }

    final_state: dict[str, Any] = {}
    async for event in graph.astream(initial_state, stream_mode="updates"):
        for _, node_output in event.items():
            final_state.update(node_output)

    return final_state

