"""SQLite database tool — create tables, insert records, and query data."""

from __future__ import annotations

import json
from typing import Any

import aiosqlite
from langchain_core.tools import tool

from src.config import settings

DB_PATH = settings.database_path


async def _ensure_table(db: aiosqlite.Connection, table: str, columns: list[str]) -> None:
    """Create table if it doesn't exist, adding any missing columns."""
    col_defs = ", ".join(f'"{c}" TEXT' for c in columns)
    await db.execute(
        f'CREATE TABLE IF NOT EXISTS "{table}" (id TEXT PRIMARY KEY, {col_defs})'
    )
    # Add any columns that don't yet exist (schema evolution)
    existing_cols = {
        row[1]
        async for row in await db.execute(f'PRAGMA table_info("{table}")')
    }
    for col in columns:
        if col not in existing_cols:
            await db.execute(f'ALTER TABLE "{table}" ADD COLUMN "{col}" TEXT')
    await db.commit()


@tool
async def upsert_records(table: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Insert or replace records into a SQLite table.

    The table is auto-created from the record keys.  Every record must contain
    an ``id`` field used as the primary key.

    Args:
        table: Table name (alphanumeric + underscore).
        records: List of dicts; must all share the same keys.

    Returns:
        ``{"inserted": N, "table": table}``
    """
    if not records:
        return {"inserted": 0, "table": table}

    columns = [k for k in records[0].keys() if k != "id"]

    async with aiosqlite.connect(DB_PATH) as db:
        await _ensure_table(db, table, columns)
        all_cols = ["id"] + columns
        placeholders = ", ".join("?" for _ in all_cols)
        col_list = ", ".join(f'"{c}"' for c in all_cols)
        sql = f'INSERT OR REPLACE INTO "{table}" ({col_list}) VALUES ({placeholders})'

        rows = [
            [str(r.get(c, "")) if not isinstance(r.get(c), str) else r.get(c, "") for c in all_cols]
            for r in records
        ]
        await db.executemany(sql, rows)
        await db.commit()

    return {"inserted": len(records), "table": table}


@tool
async def query_table(table: str, limit: int = 100, where: str | None = None) -> list[dict[str, Any]]:
    """Query rows from a SQLite table.

    Args:
        table: Table name.
        limit: Maximum number of rows to return.
        where: Optional SQL WHERE clause, e.g. ``"status = 'new'"``.

    Returns:
        List of row dicts.
    """
    sql = f'SELECT * FROM "{table}"'
    if where:
        sql += f" WHERE {where}"
    sql += f" LIMIT {limit}"

    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(sql) as cursor:
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]


@tool
async def list_tables() -> list[str]:
    """List all tables in the SQLite database.

    Returns:
        List of table names.
    """
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute("SELECT name FROM sqlite_master WHERE type='table'") as cur:
            rows = await cur.fetchall()
            return [row[0] for row in rows]


@tool
async def run_raw_sql(sql: str) -> list[dict[str, Any]]:
    """Execute an arbitrary SELECT statement and return results.

    Only SELECT statements are allowed; mutations are rejected.

    Args:
        sql: A SELECT SQL statement.

    Returns:
        List of row dicts.
    """
    if not sql.strip().upper().startswith("SELECT"):
        raise ValueError("Only SELECT statements are permitted via run_raw_sql.")

    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(sql) as cursor:
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]
