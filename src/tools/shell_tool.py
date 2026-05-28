"""Shell command executor tool — runs allow-listed subprocesses asynchronously."""

from __future__ import annotations

import asyncio
import shlex
from typing import Any

from langchain_core.tools import tool

# Only commands in this set may be invoked by an agent.
# Expand deliberately — never use a wildcard.
ALLOWED_COMMANDS: frozenset[str] = frozenset(
    [
        "curl",
        "wget",
        "jq",
        "python3",
        "pip",
        "ls",
        "cat",
        "echo",
        "wc",
        "head",
        "tail",
        "grep",
        "awk",
        "sed",
        "sort",
        "uniq",
        "date",
        "du",
        "find",
    ]
)


def _check_allowed(command: str) -> None:
    tokens = shlex.split(command)
    if not tokens:
        raise ValueError("Empty command")
    binary = tokens[0].split("/")[-1]  # strip path prefix
    if binary not in ALLOWED_COMMANDS:
        raise PermissionError(
            f"Command '{binary}' is not in the allow-list. "
            f"Allowed: {sorted(ALLOWED_COMMANDS)}"
        )


@tool
async def run_shell(command: str, timeout: int = 30) -> dict[str, Any]:
    """Run an allow-listed shell command and return its output.

    Only binaries in the hard-coded allow-list can be executed.
    Commands that produce more than 100 KB of output are truncated.

    Args:
        command: The shell command string to execute.
        timeout: Maximum seconds to wait before killing the process.

    Returns:
        A dict with keys ``stdout``, ``stderr``, ``returncode``.
    """
    _check_allowed(command)

    proc = await asyncio.create_subprocess_shell(
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(), timeout=timeout
        )
    except asyncio.TimeoutError:
        proc.kill()
        await proc.communicate()
        return {"stdout": "", "stderr": f"Command timed out after {timeout}s", "returncode": -1}

    max_bytes = 100_000
    stdout = stdout_bytes[:max_bytes].decode("utf-8", errors="replace")
    stderr = stderr_bytes[:max_bytes].decode("utf-8", errors="replace")

    return {"stdout": stdout, "stderr": stderr, "returncode": proc.returncode}
