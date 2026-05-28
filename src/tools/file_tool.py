"""File I/O tool — async read/write for text, JSON, and CSV files."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import aiofiles
from langchain_core.tools import tool

from src.config import settings


def _safe_path(filename: str) -> Path:
    """Resolve ``filename`` relative to output_dir and prevent path traversal."""
    resolved = (settings.output_dir / filename).resolve()
    if not str(resolved).startswith(str(settings.output_dir.resolve())):
        raise ValueError(f"Path traversal detected: {filename}")
    return resolved


@tool
async def write_json_file(filename: str, data: list[dict[str, Any]] | dict[str, Any]) -> str:
    """Write data to a JSON file inside the output directory.

    Args:
        filename: Relative filename, e.g. ``results.json``.
        data: The Python object to serialise as JSON.

    Returns:
        Absolute path of the written file.
    """
    path = _safe_path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    async with aiofiles.open(path, "w", encoding="utf-8") as f:
        await f.write(json.dumps(data, ensure_ascii=False, indent=2))
    return str(path)


@tool
async def write_csv_file(filename: str, rows: list[dict[str, Any]]) -> str:
    """Write a list of dicts to a CSV file inside the output directory.

    Args:
        filename: Relative filename, e.g. ``results.csv``.
        rows: List of dicts — all dicts must share the same keys.

    Returns:
        Absolute path of the written file.
    """
    if not rows:
        raise ValueError("rows must not be empty")
    path = _safe_path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    async with aiofiles.open(path, "w", encoding="utf-8", newline="") as f:
        await f.write(buf.getvalue())
    return str(path)


@tool
async def read_file(filename: str) -> str:
    """Read a text or JSON file from the output directory.

    Args:
        filename: Relative filename inside the output directory.

    Returns:
        Raw file contents as a string.
    """
    path = _safe_path(filename)
    async with aiofiles.open(path, "r", encoding="utf-8") as f:
        return await f.read()


@tool
async def list_output_files() -> list[str]:
    """List all files currently in the output directory.

    Returns:
        List of relative filenames.
    """
    base = settings.output_dir
    return [str(p.relative_to(base)) for p in sorted(base.rglob("*")) if p.is_file()]
