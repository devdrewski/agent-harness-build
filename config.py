"""Shared settings and helpers used by every version (v0 - v4) and the full harness."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI

# Windows consoles can crash on emojis; make stdout UTF-8 (harmless on Mac/Linux).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

WORKSPACE = ROOT / "workspace"          # the only folder the file tools may touch
WORKSPACE.mkdir(exist_ok=True)
MEMORY_FILE = ROOT / "memory.md"        # persistent memory (v4 and the full harness)
MCP_CONFIG_FILE = ROOT / "mcp_servers.json"

# ---------------------------------------------------------------- settings
DEFAULT_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
LOCAL_MODEL = os.getenv("LOCAL_MODEL", "qwen3:4b")
LOCAL_SMALL_MODEL = os.getenv("LOCAL_SMALL_MODEL", "qwen3:1.7b")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")

# Every provider is spoken to through the same OpenAI-style client,
# only the base_url and the API key change.
PROVIDERS = {
    "ollama": {"base_url": OLLAMA_BASE_URL, "key_env": None},
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY"},
    "anthropic": {"base_url": "https://api.anthropic.com/v1/", "key_env": "ANTHROPIC_API_KEY"},
}

DEFAULT_MODELS = {
    "ollama": LOCAL_MODEL,
    "openai": OPENAI_MODEL,
    "anthropic": ANTHROPIC_MODEL,
}


def provider_ready(provider: str) -> bool:
    """True if we have what we need to talk to this provider (a key, or Ollama)."""
    cfg = PROVIDERS.get(provider)
    if cfg is None:
        return False
    return cfg["key_env"] is None or bool(os.getenv(cfg["key_env"]))


def _client_kwargs(provider: str) -> dict:
    if provider not in PROVIDERS:
        raise SystemExit(f"Unknown LLM_PROVIDER '{provider}'. Use one of: {', '.join(PROVIDERS)}")
    cfg = PROVIDERS[provider]
    kwargs: dict = {}
    if cfg["base_url"]:
        kwargs["base_url"] = cfg["base_url"]
    if cfg["key_env"]:
        key = os.getenv(cfg["key_env"])
        if not key:
            raise SystemExit(f"{cfg['key_env']} is not set. Add it to your .env file.")
        kwargs["api_key"] = key
    else:
        kwargs["api_key"] = "ollama"      # Ollama ignores the key, but the client needs one
    return kwargs


def get_client(provider: str | None = None) -> OpenAI:
    return OpenAI(**_client_kwargs(provider or DEFAULT_PROVIDER))


def get_async_client(provider: str | None = None) -> AsyncOpenAI:
    return AsyncOpenAI(**_client_kwargs(provider or DEFAULT_PROVIDER))


def default_model(provider: str | None = None) -> str:
    return DEFAULT_MODELS[provider or DEFAULT_PROVIDER]


# ---------------------------------------------------------------- helpers
def clean(text: str | None) -> str:
    """Remove <think>...</think> blocks that some reasoning models put in their reply."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def assistant_dict(message) -> dict:
    """Turn the model's reply object into a plain dict we can store in `messages`."""
    data: dict = {"role": "assistant", "content": message.content or ""}
    if message.tool_calls:
        data["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            }
            for call in message.tool_calls
        ]
    return data


def parse_args(raw: str | None) -> dict:
    """The model sends tool arguments as a JSON string; turn it into a dict."""
    if not raw:
        return {}
    args = json.loads(raw)
    return args if isinstance(args, dict) else {}


def safe_path(filename: str) -> Path:
    """Resolve a filename inside the workspace and refuse anything outside it."""
    root = WORKSPACE.resolve()
    path = (root / filename).resolve()
    if path != root and root not in path.parents:
        raise ValueError("Access outside the workspace is not allowed.")
    return path


def explain_error(exc: Exception) -> str:
    name = type(exc).__name__
    text = str(exc)
    if "Connection" in name:
        return (
            "Could not reach the model server. If you use Ollama, start it and pull a model "
            "(`ollama pull qwen3:4b`, then check `ollama list`). Otherwise check your internet and API key."
        )
    if "not found" in text.lower():
        return f"Model not found: {text}\nSet LOCAL_MODEL in .env to a model shown by `ollama list`."
    return f"Error ({name}): {text}"


def mcp_attr(obj, snake: str, camel: str, default=None):
    """The mcp library renamed some fields (inputSchema -> input_schema, isError -> is_error).
    This reads whichever name the installed version uses."""
    if hasattr(obj, snake):
        return getattr(obj, snake)
    return getattr(obj, camel, default)
