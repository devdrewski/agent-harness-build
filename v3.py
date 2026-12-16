"""v3: MCP servers (Model Context Protocol).

MCP lets us plug in ready-made tools instead of hard-coding every tool. We start each
MCP server as a small program, ask it "which tools do you have?", add those tools to
the schema the model sees, and forward the model's calls to the right server.

Two MCP servers are used: `time` (current time / time zones) and `fetch` (download web pages).
MCP is asynchronous, so this version uses async/await.

Run:  python v3.py
Try:  "What is the current time in Lagos?"   /   "Fetch https://example.com and summarise it."
"""
import asyncio
import json
import sys
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from config import (
    WORKSPACE, assistant_dict, clean, default_model, explain_error,
    get_async_client, mcp_attr, parse_args, safe_path,
)

client = get_async_client()
MODEL = default_model()
MAX_STEPS = 20
MAX_TOOL_OUTPUT = 8000

# stdio = "start this program on my computer and talk to it through its input/output".
# sys.executable means "the Python from THIS virtual environment", so nothing extra to install.
MCP_SERVERS = {
    "time": {"command": sys.executable, "args": ["-m", "mcp_server_time"]},
    "fetch": {"command": sys.executable, "args": ["-m", "mcp_server_fetch"]},
}


# ------------------------------------------------------------------ local tools (same as v2)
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


LOCAL_TOOLS = {"list_files": list_files, "read_file": read_file, "write_file": write_file}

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
]


# ------------------------------------------------------------------ MCP
async def connect_mcp_servers(stack: AsyncExitStack):
    """Start every MCP server, discover its tools, and return (tool_name -> session, schemas)."""
    tool_sessions: dict = {}
    schemas: list = []
    for server_name, cfg in MCP_SERVERS.items():
        try:
            params = StdioServerParameters(command=cfg["command"], args=cfg.get("args", []), env=cfg.get("env"))
            read, write = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            listing = await session.list_tools()
            for tool in listing.tools:
                tool_sessions[tool.name] = session
                schemas.append({"type": "function", "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": mcp_attr(tool, "input_schema", "inputSchema"),   # MCP already gives us a JSON schema
                }})
            print(f"✅ MCP server connected: {server_name} ({', '.join(t.name for t in listing.tools)})")
        except Exception as exc:
            print(f"⚠️  Could not connect to MCP server '{server_name}': {exc}")
    return tool_sessions, schemas


async def call_tool(name: str, args: dict, tool_sessions: dict) -> str:
    """Local tool or MCP tool? The model cannot tell the difference, and neither can the loop."""
    if name in LOCAL_TOOLS:
        return str(LOCAL_TOOLS[name](**args))
    session = tool_sessions.get(name)
    if session is None:
        return f"Error: unknown tool '{name}'."
    result = await session.call_tool(name, args)
    text = "\n".join(block.text for block in result.content if getattr(block, "text", None))
    if len(text) > MAX_TOOL_OUTPUT:
        text = text[:MAX_TOOL_OUTPUT] + "\n...[truncated]"
    return f"Error: {text}" if mcp_attr(result, "is_error", "isError", False) else text


# ------------------------------------------------------------------ agent loop
async def run_agent(user_input: str, messages: list, schemas: list, tool_sessions: dict) -> str:
    messages.append({"role": "user", "content": user_input})
    for _ in range(MAX_STEPS):
        response = await client.chat.completions.create(model=MODEL, messages=messages, tools=schemas)
        message = response.choices[0].message
        messages.append(assistant_dict(message))

        if not message.tool_calls:
            return clean(message.content)

        for call in message.tool_calls:
            name = call.function.name
            try:
                args = parse_args(call.function.arguments)
                print(f"  🔧 tool call: {name}({args})")
                result = await call_tool(name, args, tool_sessions)
            except Exception as exc:
                result = f"Error: {exc}"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "Stopped: the agent used too many steps without finishing."


async def main() -> None:
    messages = [{"role": "system", "content": "You are a helpful assistant with file tools and MCP tools. Use tools when they help, then give a short final answer."}]
    async with AsyncExitStack() as stack:
        tool_sessions, mcp_schemas = await connect_mcp_servers(stack)
        schemas = LOCAL_TOOL_SCHEMAS + mcp_schemas
        print(f"\nv3 - MCP with {MODEL}. {len(schemas)} tools available. Type q to quit.\n")
        while True:
            user_input = (await asyncio.to_thread(input, "You: ")).strip()
            if user_input.lower() in {"q", "quit", "exit"}:
                break
            if not user_input:
                continue
            start = len(messages)
            try:
                print(f"\n🤖 {await run_agent(user_input, messages, schemas, tool_sessions)}\n")
            except Exception as exc:
                del messages[start:]                      # undo the failed turn
                print(f"\n⚠️  {explain_error(exc)}\n")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")
