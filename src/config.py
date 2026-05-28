from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Runtime / Provider Selection ──────────────────────────────────────────
    runtime_mode: str = "direct_api"  # direct_api | cursor_sdk
    llm_provider: str = "anthropic"   # anthropic | openai_compatible
    llm_model: str = "claude-sonnet-4-5"

    # ── Anthropic ─────────────────────────────────────────────────────────────
    anthropic_api_key: str = ""

    # ── OpenAI-compatible providers (DeepSeek, Qwen gateways, etc.) ──────────
    openai_compatible_api_key: str = ""
    openai_compatible_base_url: str = ""

    # ── Elsevier / Scopus ─────────────────────────────────────────────────────
    # API key: https://dev.elsevier.com  (register, then create an API key)
    scopus_api_key: str = ""
    # Institutional token: provided by your university library portal.
    # Without this you get metadata only; with it you get ScienceDirect full-text.
    scopus_inst_token: str = ""

    # ── Semantic Scholar ──────────────────────────────────────────────────────
    # Free registration at https://www.semanticscholar.org/product/api
    # Without a key requests are rate-limited to 100/5min; with a key: 1/sec.
    semantic_scholar_api_key: str = ""

    # ── Slack (optional notification) ─────────────────────────────────────────
    slack_bot_token: str = ""
    slack_channel: str = "#general"

    # ── Database ──────────────────────────────────────────────────────────────
    database_path: Path = Path("./data/academic.db")

    # ── Output ────────────────────────────────────────────────────────────────
    output_dir: Path = Path("./data/output")

    # ── HTTP ──────────────────────────────────────────────────────────────────
    http_timeout: int = 60          # PDF downloads can be slow
    http_max_retries: int = 3
    http_user_agent: str = "langgraph-academic-agent/0.2.0 (research; mailto:your@email.com)"

    # ── Search ────────────────────────────────────────────────────────────────
    min_publication_year: int = 2016    # hard date floor
    max_results_per_source: int = 25    # per API per run

    # ── Agent ─────────────────────────────────────────────────────────────────
    agent_max_iterations: int = 10
    agent_verbose: bool = True


settings = Settings()

settings.database_path.parent.mkdir(parents=True, exist_ok=True)
settings.output_dir.mkdir(parents=True, exist_ok=True)
