"""Slack notification tool — posts messages and rich Block Kit attachments."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool
from slack_sdk.errors import SlackApiError
from slack_sdk.web.async_client import AsyncWebClient

from src.config import settings


def _client() -> AsyncWebClient:
    return AsyncWebClient(token=settings.slack_bot_token)


@tool
async def send_slack_message(text: str, channel: str | None = None) -> dict[str, Any]:
    """Send a plain-text message to a Slack channel.

    Args:
        text: Message body. Supports Slack mrkdwn formatting.
        channel: Target channel (e.g. ``#alerts``). Defaults to the configured channel.

    Returns:
        Slack API response metadata: ``ok``, ``ts``, ``channel``.
    """
    target = channel or settings.slack_channel
    client = _client()
    try:
        resp = await client.chat_postMessage(channel=target, text=text)
        return {"ok": resp["ok"], "ts": resp["ts"], "channel": resp["channel"]}
    except SlackApiError as exc:
        return {"ok": False, "error": str(exc)}


@tool
async def send_slack_summary(
    title: str,
    stats: dict[str, Any],
    output_file: str | None = None,
    channel: str | None = None,
) -> dict[str, Any]:
    """Send a structured Block Kit summary card to Slack.

    Args:
        title: Card headline.
        stats: Key-value pairs to display as fields (e.g. records scraped, errors).
        output_file: Optional path to the saved output file to mention.
        channel: Target channel. Defaults to the configured channel.

    Returns:
        Slack API response metadata.
    """
    target = channel or settings.slack_channel

    fields = [
        {"type": "mrkdwn", "text": f"*{k}*\n{v}"} for k, v in stats.items()
    ]

    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": title, "emoji": True},
        },
        {"type": "section", "fields": fields},
    ]

    if output_file:
        blocks.append(
            {
                "type": "context",
                "elements": [
                    {"type": "mrkdwn", "text": f":floppy_disk: Saved to `{output_file}`"}
                ],
            }
        )

    client = _client()
    try:
        resp = await client.chat_postMessage(
            channel=target,
            text=title,   # fallback for notifications
            blocks=blocks,
        )
        return {"ok": resp["ok"], "ts": resp["ts"], "channel": resp["channel"]}
    except SlackApiError as exc:
        return {"ok": False, "error": str(exc)}
