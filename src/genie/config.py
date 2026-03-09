# src/genie/config.py
# Configuration system: load/save ~/.genie/config.json, first-run wizard,
# and the LLM factory function.
#
# The config file stores the user's chosen provider, model, and API keys.
# It lives in ~/.genie/ (a global directory, not workspace-specific) so the
# same config works from any workspace.
#
# On first run, first_run_setup() is called interactively to collect these
# values. After that, load_config() reads the saved file on every startup.

import json
import os
import stat
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from rich.console import Console
from rich.prompt import Confirm, Prompt

# Load .env files at import time so environment variables are available
# as a fallback for API keys not yet stored in config.
load_dotenv()

console = Console()

# Where the config file lives globally (not per-workspace)
CONFIG_DIR = Path.home() / ".genie"
CONFIG_PATH = CONFIG_DIR / "config.json"

# Default models for each supported provider.
# These are used in the first-run wizard and /model command.
PROVIDER_DEFAULTS = {
    "anthropic": "claude-sonnet-4-20250514",
    "openai": "gpt-4o",
    "ollama": "qwen3-coder",
    "groq": "llama-3.3-70b-versatile",
}


def load_config() -> dict | None:
    """Read ~/.genie/config.json and return the parsed dict.

    Returns None if the file doesn't exist (triggers first-run setup)
    or if the JSON is malformed (triggers re-setup with a warning).
    """
    if not CONFIG_PATH.exists():
        return None

    try:
        return json.loads(CONFIG_PATH.read_text())
    except json.JSONDecodeError:
        console.print("[yellow]Warning: config.json is malformed. Re-running setup.[/yellow]")
        return None


def save_config(config: dict) -> None:
    """Write config dict to ~/.genie/config.json.

    Creates ~/.genie/ if it doesn't exist.
    Sets file permissions to 0o600 (owner read/write only) since the file
    contains API keys.
    """
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(config, indent=2))
    # Restrict permissions: only the owner can read or write this file
    CONFIG_PATH.chmod(0o600)


def first_run_setup() -> dict:
    """Interactive wizard to collect provider, model, and API keys on first run.

    Uses Rich prompts for a polished terminal experience. Returns the completed
    config dict (which has already been saved to disk).
    """
    console.print("\n[bold cyan]Welcome to Genie! Let's set up your configuration.[/bold cyan]\n")

    # --- Step 1: Select provider ---
    providers = list(PROVIDER_DEFAULTS.keys())
    console.print("Select your LLM provider:")
    for i, provider in enumerate(providers, 1):
        default_model = PROVIDER_DEFAULTS[provider]
        console.print(f"  [bold]{i}.[/bold] {provider}  [dim](default: {default_model})[/dim]")

    choice = Prompt.ask("\nProvider number", default="1")
    try:
        provider = providers[int(choice) - 1]
    except (ValueError, IndexError):
        console.print("[yellow]Invalid choice, defaulting to anthropic.[/yellow]")
        provider = "anthropic"

    # --- Step 2: Enter API key (skip for Ollama — it's local) ---
    api_keys = {}
    if provider != "ollama":
        api_key = Prompt.ask(f"\n{provider} API key", password=True)
        api_keys[provider] = api_key

    # --- Step 3: Choose model (accept default or enter custom) ---
    default_model = PROVIDER_DEFAULTS[provider]
    model = Prompt.ask(f"\nModel name", default=default_model)

    # --- Step 4: Optional Tavily web search ---
    console.print()
    enable_search = Confirm.ask(
        "Enable web search? (requires a free Tavily API key — https://app.tavily.com)",
        default=False,
    )
    if enable_search:
        tavily_key = Prompt.ask("Tavily API key", password=True)
        api_keys["tavily"] = tavily_key

    # --- Build and save config ---
    config = {
        "provider": provider,
        "model": model,
        "api_keys": api_keys,
    }
    save_config(config)
    console.print("\n[green]Configuration saved![/green]\n")
    return config


def create_llm(config: dict) -> BaseChatModel:
    """Create and return a LangChain chat model from the config dict.

    Uses init_chat_model() which accepts "provider:model" format and returns
    the appropriate subclass (ChatAnthropic, ChatOpenAI, etc.) automatically.
    This is the only place in the codebase where an LLM is instantiated.

    For providers that need an API key (anthropic, openai, groq), the key is
    read from config first, then falls back to environment variables.
    """
    provider = config["provider"]
    model = config["model"]

    # Look up the API key: config file takes priority, env vars are fallback.
    # Ollama is local and needs no key.
    api_key = config.get("api_keys", {}).get(provider)
    if not api_key and provider != "ollama":
        # Fall back to standard environment variable names
        env_var_names = {
            "anthropic": "ANTHROPIC_API_KEY",
            "openai": "OPENAI_API_KEY",
            "groq": "GROQ_API_KEY",
        }
        api_key = os.environ.get(env_var_names.get(provider, ""))

    kwargs = {}
    if api_key:
        kwargs["api_key"] = api_key

    return init_chat_model(f"{provider}:{model}", **kwargs)
