"""The full agent harness: everything from v0-v4 in one program, plus model routing.

  * agent loop            - keeps going until the model gives a final answer
  * local tools           - list_files, read_file, write_file, save_memory (arguments checked with pydantic)
  * MCP servers           - loaded from mcp_servers.json, tools discovered at start-up
  * persistent memory     - memory.md is injected into the system prompt
  * model routing         - switch models mid-conversation with /model
  * slash commands        - /models  /model <name>  /tools  /memory  /help  /quit

Run:  python harness.py
"""
from __future__ import annotations

import asyncio
import json
import sys
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, ValidationError

from config import (
    ANTHROPIC_MODEL, DEFAULT_PROVIDER, LOCAL_MODEL, LOCAL_SMALL_MODEL, MCP_CONFIG_FILE,
    MEMORY_FILE, OPENAI_MODEL, WORKSPACE, assistant_dict, clean, explain_error,
    get_async_client, mcp_attr, parse_args, provider_ready, safe_path,
)

MAX_STEPS = 20
MAX_TOOL_OUTPUT = 8000

# ------------------------------------------------------------------ model routing
# Add any model you like here. `provider` decides which server and key are used.
MODELS = {
    "local":       {"provider": "ollama",    "model": LOCAL_MODEL},
    "local-small": {"provider": "ollama",    "model": LOCAL_SMALL_MODEL},
    "gpt":         {"provider": "openai",    "model": OPENAI_MODEL},
    "claude":      {"provider": "anthropic", "model": ANTHROPIC_MODEL},
}
STARTING_MODEL = {"ollama": "local", "openai": "gpt", "anthropic": "claude"}.get(DEFAULT_PROVIDER, "local")


# ------------------------------------------------------------------ memory
def load_memory() -> str:
    if not MEMORY_FILE.exists():
        MEMORY_FILE.write_text("# Memory\n", encoding="utf-8")
    return MEMORY_FILE.read_text(encoding="utf-8")


def save_memory(memory: str) -> str:
    with MEMORY_FILE.open("a", encoding="utf-8") as f:
        f.write(f"- {memory.strip()}\n")
    return "Saved to memory."


def build_system_prompt() -> str:
    return (
        "You are a helpful personal assistant running inside an agent harness. "
        "You can use file tools, MCP tools, and persistent memory. Use tools when they help, "
        "keep going until the task is done, then give a short final answer.\n"
        "When the user tells you something worth remembering (name, age, preferences, facts), "
        "call save_memory with a short note.\n\n"
        f"Here is everything you remember so far:\n{load_memory()}"
    )


# ------------------------------------------------------------------ local tools
def list_files() -> str:
    names = sorted(p.name for p in WORKSPACE.iterdir() if not p.name.startswith("."))
    return json.dumps(names) if names else "The workspace is empty."


def read_file(filename: str) -> str:
    path = safe_path(filename)
    if not path.is_file():
        return f"Error: '{filename}' does not exist in the workspace."
    return path.read_text(encoding="utf-8")


def write_file(filename: str, content: str) -> str:
    path = safe_path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to '{filename}'."


# Pydantic models describe (and check) the arguments each tool accepts.
class NoArgs(BaseModel):
    pass


class ReadFileArgs(BaseModel):
    filename: str


class WriteFileArgs(BaseModel):
    filename: str
    content: str


class SaveMemoryArgs(BaseModel):
    memory: str


LOCAL_TOOLS = {
    "list_files":  (list_files, NoArgs),
    "read_file":   (read_file, ReadFileArgs),
    "write_file":  (write_file, WriteFileArgs),
    "save_memory": (save_memory, SaveMemoryArgs),
}

LOCAL_TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "list_files", "description": "List the files in the workspace directory.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read the contents of a file in the workspace directory.",
        "parameters": {"type": "object",
                       "properties": {"filename": {"type": "string", "description": "Name of the file to read"}},
                       "required": ["filename"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Create or overwrite a file in the workspace directory.",
        "parameters": {"type": "object",
                       "properties": {"filename": {"type": "string", "description": "Name of the file to write"},
                                      "content": {"type": "string", "description": "Full text to put in the file"}},
                       "required": ["filename", "content"]}}},
    {"type": "function", "function": {
        "name": "save_memory",
        "description": "Save a short note about the user to long-term memory so it is remembered in future sessions.",
        "parameters": {"type": "object",
                       "properties": {"memory": {"type": "string", "description": "The fact to remember"}},
                       "required": ["memory"]}}},
]


# ------------------------------------------------------------------ MCP config
def load_mcp_config() -> dict:
    if not MCP_CONFIG_FILE.exists():
        return {}
    data = json.loads(MCP_CONFIG_FILE.read_text(encoding="utf-8"))
    servers = data.get("mcpServers", {})
    for cfg in servers.values():
        if cfg.get("command") in {"python", "python3"}:
            cfg["command"] = sys.executable        # use the Python from this virtual environment
    return servers


# ------------------------------------------------------------------ the harness
class Harness:
    def __init__(self) -> None:
        self.model_key = STARTING_MODEL
        self.clients: dict = {}
        self.tool_sessions: dict = {}
        self.mcp_schemas: list = []
        self.messages: list = [{"role": "system", "content": build_system_prompt()}]

    # --- tools -----------------------------------------------------
    @property
    def schemas(self) -> list:
        return LOCAL_TOOL_SCHEMAS + self.mcp_schemas

    async def connect_mcp(self, stack: AsyncExitStack) -> None:
        for server_name, cfg in load_mcp_config().items():
            try:
                params = StdioServerParameters(command=cfg["command"], args=cfg.get("args", []), env=cfg.get("env"))
                read, write = await stack.enter_async_context(stdio_client(params))
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                listing = await session.list_tools()
                for tool in listing.tools:
                    self.tool_sessions[tool.name] = session
                    self.mcp_schemas.append({"type": "function", "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": mcp_attr(tool, "input_schema", "inputSchema"),
                    }})
                print(f"✅ MCP connected: {server_name} ({', '.join(t.name for t in listing.tools)})")
            except Exception as exc:
                print(f"⚠️  Could not connect to MCP server '{server_name}': {exc}")

    async def call_tool(self, name: str, args: dict) -> str:
        if name in LOCAL_TOOLS:
            func, args_model = LOCAL_TOOLS[name]
            try:
                checked = args_model(**args)                 # pydantic validates the model's arguments
            except ValidationError as exc:
                return f"Error: invalid arguments for {name}: {exc.errors(include_url=False)}"
            result = str(func(**checked.model_dump()))
            if name == "save_memory":                        # refresh the system prompt so memory is live
                self.messages[0]["content"] = build_system_prompt()
            return result
        session = self.tool_sessions.get(name)
        if session is None:
            return f"Error: unknown tool '{name}'."
        result = await session.call_tool(name, args)
        text = "\n".join(block.text for block in result.content if getattr(block, "text", None))
        if len(text) > MAX_TOOL_OUTPUT:
            text = text[:MAX_TOOL_OUTPUT] + "\n...[truncated]"
        return f"Error: {text}" if mcp_attr(result, "is_error", "isError", False) else text

    async def run_tool_call(self, call) -> str:
        name = call.function.name
        try:
            args = parse_args(call.function.arguments)
        except json.JSONDecodeError:
            return "Error: the tool arguments were not valid JSON."
        print(f"  🔧 tool call: {name}({args})")
        try:
            return await self.call_tool(name, args)
        except Exception as exc:
            return f"Error: {exc}"

    # --- the agent loop --------------------------------------------
    def client_for(self, provider: str):
        if provider not in self.clients:
            self.clients[provider] = get_async_client(provider)
        return self.clients[provider]

    async def run_agent(self, user_input: str) -> str:
        cfg = MODELS[self.model_key]
        client = self.client_for(cfg["provider"])
        start = len(self.messages)
        self.messages.append({"role": "user", "content": user_input})
        try:
            for _ in range(MAX_STEPS):
                response = await client.chat.completions.create(
                    model=cfg["model"], messages=self.messages, tools=self.schemas
                )
                message = response.choices[0].message
                self.messages.append(assistant_dict(message))
                if not message.tool_calls:
                    return clean(message.content)
                for call in message.tool_calls:
                    result = await self.run_tool_call(call)
                    self.messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
            return "Stopped: the agent used too many steps without finishing."
        except Exception:
            del self.messages[start:]                        # undo the failed turn, keep the session usable
            raise

    # --- slash commands --------------------------------------------
    def command(self, line: str) -> bool:
        """Handle a /command. Returns False when the user wants to quit."""
        parts = line.split()
        cmd, rest = parts[0].lower(), parts[1:]
        if cmd in {"/quit", "/exit", "/q"}:
            return False
        if cmd == "/help":
            print("Commands: /models  /model <name>  /tools  /memory  /help  /quit")
        elif cmd == "/models":
            for key, cfg in MODELS.items():
                marker = "👉" if key == self.model_key else "  "
                status = "" if provider_ready(cfg["provider"]) else "   (no API key set)"
                print(f"{marker} {key:<12} {cfg['provider']}/{cfg['model']}{status}")
        elif cmd == "/model":
            if not rest or rest[0] not in MODELS:
                print(f"Usage: /model <name>. Choose from: {', '.join(MODELS)}")
            elif not provider_ready(MODELS[rest[0]]["provider"]):
                print(f"Cannot switch: no API key set for '{MODELS[rest[0]]['provider']}'. Add it to .env.")
            else:
                self.model_key = rest[0]
                cfg = MODELS[self.model_key]
                print(f"Switched to {self.model_key} ({cfg['provider']}/{cfg['model']})")
        elif cmd == "/tools":
            print("Local tools:")
            for schema in LOCAL_TOOL_SCHEMAS:
                print(f"  - {schema['function']['name']}: {schema['function']['description']}")
            print("MCP tools:" if self.mcp_schemas else "MCP tools: (none connected)")
            for schema in self.mcp_schemas:
                first_line = (schema["function"]["description"] or "").strip().splitlines()[:1]
                print(f"  - {schema['function']['name']}: {first_line[0] if first_line else ''}")
        elif cmd == "/memory":
            print(load_memory())
        else:
            print("Unknown command. Type /help")
        return True


async def main() -> None:
    harness = Harness()
    async with AsyncExitStack() as stack:
        print("Starting harness...")
        await harness.connect_mcp(stack)
        cfg = MODELS[harness.model_key]
        print(f"\nHarness ready. Model: {harness.model_key} ({cfg['provider']}/{cfg['model']}). "
              f"{len(harness.schemas)} tools. Type /help for commands.\n")
        while True:
            line = (await asyncio.to_thread(input, "You: ")).strip()
            if not line:
                continue
            if line.startswith("/"):
                if not harness.command(line):
                    break
                continue
            try:
                reply = await harness.run_agent(line)
            except Exception as exc:
                print(f"\n⚠️  {explain_error(exc)}\n")
                continue
            print(f"\n🤖 {reply or '(the model returned no text)'}\n")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")
