# langgraph-agent — Academic Research Gap Analysis

A multi-agent pipeline that searches academic databases, parses paper full text (PDF/HTML/XML), and extracts research gaps with verbatim evidence.

Now supports:
- runtime selection: `direct_api` or `cursor_sdk`
- provider selection: `anthropic` or `openai_compatible` (DeepSeek/Qwen gateways)

---

## Architecture

```mermaid
flowchart LR
  userInput[User Topic] --> runtimeSelector
  runtimeSelector -->|"direct_api"| directRuntime
  runtimeSelector -->|"cursor_sdk"| cursorRuntime

  subgraph directRuntime [Direct API Runtime]
    llmFactory --> anthProvider
    llmFactory --> openaiCompatProvider
  end

  subgraph cursorRuntime [Cursor SDK Runtime]
    cursorRunner --> sharedGraph
  end

  directRuntime --> sharedGraph
  sharedGraph --> reportOutput[report.md + gaps.json]
```

Business nodes remain unchanged:
`orchestrator -> search_agent -> fetcher_agent -> parser_agent -> gap_analyzer -> reporter`

LLM is still used only in:
- `orchestrator` (query planning)
- `gap_analyzer` (evidence-grounded gap extraction)

---

## Model / Runtime Matrix

| Runtime | Provider | Typical model examples | Required settings |
|---|---|---|---|
| `direct_api` | `anthropic` | `claude-sonnet-4-5`, `claude-opus-4-1` | `ANTHROPIC_API_KEY`, `LLM_MODEL` |
| `direct_api` | `openai_compatible` | `deepseek-chat`, `qwen-plus`, `qwen-max` | `OPENAI_COMPATIBLE_API_KEY`, `OPENAI_COMPATIBLE_BASE_URL`, `LLM_MODEL` |
| `cursor_sdk` | any (SDK side) | depends on Cursor runtime | `RUNTIME_MODE=cursor_sdk` + installed `cursor-sdk` |

---

## Quickstart

```bash
cd /Users/superzmh/Downloads/langgraph-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Run:

```bash
python main.py "short-term EV charging utilization prediction using graphical models"
```

Outputs:
- `data/output/report_YYYYMMDD_HHMMSS.md`
- `data/output/gaps_YYYYMMDD_HHMMSS.json`

---

## Configuration

### Core switches

| Variable | Default | Meaning |
|---|---|---|
| `RUNTIME_MODE` | `direct_api` | `direct_api` or `cursor_sdk` |
| `LLM_PROVIDER` | `anthropic` | `anthropic` or `openai_compatible` |
| `LLM_MODEL` | `claude-sonnet-4-5` | model id for selected provider |

### Anthropic direct

```env
RUNTIME_MODE=direct_api
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-4-5
ANTHROPIC_API_KEY=your-key
```

### DeepSeek (OpenAI-compatible) direct

```env
RUNTIME_MODE=direct_api
LLM_PROVIDER=openai_compatible
LLM_MODEL=deepseek-chat
OPENAI_COMPATIBLE_BASE_URL=https://api.deepseek.com/v1
OPENAI_COMPATIBLE_API_KEY=your-deepseek-key
```

### Qwen (OpenAI-compatible gateway) direct

```env
RUNTIME_MODE=direct_api
LLM_PROVIDER=openai_compatible
LLM_MODEL=qwen-plus
OPENAI_COMPATIBLE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
OPENAI_COMPATIBLE_API_KEY=your-qwen-key
```

### Cursor SDK runtime

```env
RUNTIME_MODE=cursor_sdk
# LLM_PROVIDER / keys are optional for this runtime path.
```

If `cursor-sdk` is missing in this mode, the app returns a clear runtime error and suggests switching back to `direct_api`.

---

## Academic Data Sources

- Scopus API (`SCOPUS_API_KEY`)
- ScienceDirect full-text API (`SCOPUS_INST_TOKEN`, optional)
- arXiv API
- Semantic Scholar API (`SEMANTIC_SCHOLAR_API_KEY`, optional but recommended)

Hard date floor is enforced via:
- `MIN_PUBLICATION_YEAR` (default `2016`)

---

## Install Requirements

Core:
- `langgraph`, `langchain-core`
- `langchain-anthropic`
- `langchain-openai`
- `cursor-sdk`
- `httpx`, `beautifulsoup4`, `lxml`, `pdfplumber`, `xmltodict`

---

## Notes For GitHub Users

This repository is designed for configuration-based switching:
- no code changes needed to switch Anthropic/DeepSeek/Qwen
- no code changes needed to switch `direct_api`/`cursor_sdk`
- just update `.env` values

When sharing publicly, keep `.env` out of git and provide `.env.example` only.

