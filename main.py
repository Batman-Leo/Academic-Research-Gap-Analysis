"""Entry point — run the academic research gap analysis workflow from the CLI."""

from __future__ import annotations

import asyncio
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.pretty import pretty_repr

from src.config import settings
from src.graph.state import AcademicAgentState
from src.graph.workflow import graph
from src.runtime.cursor_sdk_runner import run_with_cursor_sdk

app = typer.Typer(
    help=(
        "Academic Research Gap Analysis Agent — "
        "powered by LangGraph with selectable runtime/model provider."
    )
)
console = Console()


async def _run(topic: str, verbose: bool) -> dict[str, Any]:
    """Execute the full 6-node workflow and stream node events to stdout."""
    if settings.runtime_mode == "cursor_sdk":
        return await run_with_cursor_sdk(topic=topic, verbose=verbose)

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
        for node_name, node_output in event.items():
            if verbose:
                console.print(
                    Panel(
                        pretty_repr(node_output, max_string=300),
                        title=f"[bold cyan]{node_name}[/bold cyan]",
                        border_style="dim",
                    )
                )
            final_state.update(node_output)

    return final_state


@app.command()
def run(
    topic: str = typer.Argument(
        ...,
        help=(
            "Plain-language research topic, e.g. "
            "\"short-term EV charging utilization prediction using graphical models\""
        ),
    ),
    verbose: bool = typer.Option(True, "--verbose/--quiet", help="Stream node output."),
) -> None:
    """Run the full research gap analysis pipeline for TOPIC."""
    console.rule("[bold]Academic Research Gap Analysis Agent[/bold]")
    console.print(f"[dim]Topic:[/dim] {topic}\n")

    final = asyncio.run(_run(topic, verbose))

    console.rule("[bold]Summary[/bold]")

    if final.get("error"):
        console.print(f"[red]Pipeline error:[/red] {final['error']}")
        raise typer.Exit(1)

    papers = final.get("parsed_papers", [])
    gaps = final.get("research_gaps", [])
    full_text = sum(1 for p in papers if p.get("parse_method") != "abstract_only")

    console.print(f"[green]✓[/green] Papers analysed:  {len(papers)} ({full_text} full-text)")
    console.print(f"[green]✓[/green] Research gaps:    {len(gaps)}")
    console.print(f"[green]✓[/green] Report:           {final.get('report_file', 'n/a')}")
    console.print(f"[green]✓[/green] Machine-readable: {final.get('gaps_json_file', 'n/a')}")

    search_errors = final.get("search_errors", [])
    if search_errors:
        console.print(f"\n[yellow]Search warnings ({len(search_errors)}):[/yellow]")
        for e in search_errors[:5]:
            console.print(f"  [dim]{e}[/dim]")


if __name__ == "__main__":
    app()
