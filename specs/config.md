# Configuration Specification

## Overview
The configuration system handles first-run setup, persistent config storage, and LLM instantiation. Users never need to manually set environment variables or edit `.env` files — the first-run wizard handles everything interactively.

---

## Module: `src/genie/config.py`

### Config File Location

```
~/.genie/config.json
```

The `~/.genie/` directory is created automatically on first run.

### Config Schema

```json
{
  "provider": "anthropic",
  "model": "claude-sonnet-4-20250514",
  "api_keys": {
    "anthropic": "sk-ant-...",
    "openai": "sk-...",
    "groq": "gsk_...",
    "tavily": "tvly-..."
  }
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `provider` | string | yes | One of: `"anthropic"`, `"openai"`, `"ollama"`, `"groq"` |
| `model` | string | yes | Model identifier for the chosen provider |
| `api_keys` | object | yes | Map of service name → API key string. Ollama has no key. |
| `api_keys.tavily` | string | no | Tavily Search API key. Optional — web search is disabled if absent. |

---

## Supported Providers and Default Models

| Provider | Default Model | Requires API Key |
|----------|--------------|-----------------|
| `anthropic` | `claude-sonnet-4-20250514` | Yes |
| `openai` | `gpt-4o` | Yes |
| `ollama` | `qwen3-coder` | No (local) |
| `groq` | `llama-3.3-70b-versatile` | Yes |

---

## Functions

### `load_config() -> dict | None`

Reads `~/.genie/config.json` and returns parsed dict. Returns `None` if the file does not exist.

**Behavior:**
1. Check if `~/.genie/config.json` exists
2. If yes: read and parse JSON, return dict
3. If no: return `None`
4. If JSON is malformed: print a warning, return `None` (triggers re-setup)

### `save_config(config: dict) -> None`

Writes the config dict to `~/.genie/config.json`.

**Behavior:**
1. Create `~/.genie/` directory if it doesn't exist (`mkdir -p` equivalent)
2. Write JSON with `indent=2` for readability
3. Set file permissions to user-only (`0o600`) since it contains API keys

### `first_run_setup() -> dict`

Interactive wizard that prompts the user for configuration. Uses Rich prompts for a polished experience.

**Flow:**
1. Display welcome banner: "Welcome to Genie! Let's set up your configuration."
2. **Select provider:** Present numbered list of providers. User picks one.
3. **Enter API key:** Prompt for API key (password-style input, hidden). Skip for Ollama.
4. **Select model:** Show default model for the chosen provider. User can accept default or enter a custom model name.
5. **Tavily Search (optional):** Ask "Would you like to enable web search? (requires a free Tavily API key — https://app.tavily.com)". If yes, prompt for the key. If no, skip.
6. Build config dict, call `save_config()`, return config.

**Rich UI elements:**
- Use `rich.prompt.Prompt` for text input
- Use `rich.prompt.Confirm` for yes/no questions
- Use `rich.console.Console().print()` for formatted output
- API key input should use `password=True` to hide the value

### `create_llm(config: dict) -> BaseChatModel`

Factory function that returns a configured LangChain chat model.

**Implementation:**
```python
from langchain.chat_models import init_chat_model

def create_llm(config: dict) -> BaseChatModel:
    provider = config["provider"]
    model = config["model"]
    api_key = config["api_keys"].get(provider)

    # init_chat_model accepts "provider:model" format
    # and handles provider-specific initialization
    kwargs = {}
    if api_key:
        kwargs["api_key"] = api_key

    return init_chat_model(f"{provider}:{model}", **kwargs)
```

**Notes:**
- `init_chat_model` is the official LangChain way to instantiate any chat model from a string identifier
- It returns the appropriate subclass (`ChatAnthropic`, `ChatOpenAI`, etc.) automatically
- For Ollama, no API key is passed — it connects to `localhost:11434` by default
- This is the ONLY place in the codebase that creates an LLM instance

---

## First-Run Detection

In `cli.py`, at startup:

```python
config = load_config()
if config is None:
    config = first_run_setup()
```

This ensures the wizard runs exactly once, on the first invocation.

---

## Reconfiguration

The `/configure` slash command re-runs `first_run_setup()`, overwriting the existing config file. This lets users switch providers or update API keys without manually editing JSON.

---

## Environment Variable Fallback

While the config file is primary, `python-dotenv` is loaded at startup to support `.env` files as a convenience. Environment variables do NOT override the config file — they are only used if a specific provider's API key is missing from config. This is a fallback, not the primary mechanism.

Priority order for API keys:
1. `~/.genie/config.json` (primary)
2. Environment variable (e.g., `ANTHROPIC_API_KEY`) via `.env` or shell (fallback)
