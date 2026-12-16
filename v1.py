"""v1: Tool calling (one round only).

An LLM cannot run code. It can only SAY it wants to call a tool. Our code runs the
tool and hands the result back. Here we give it two tools: list_files and read_file.

Limitation on purpose: only ONE round of tool calls is allowed. If the model needs a
second round (e.g. list files, THEN read them) the final answer comes back blank.
v2 fixes this with the agent loop.

Run:  python v1.py
"""
import json

from config import (
    WORKSPACE, assistant_dict, clean, default_model, explain_error,
    get_client, parse_args, safe_path,
)

client = get_client()
MODEL = default_model()


# ------------------------------------------------------------------ tools
def list_files() -> str:
    names = sorted(p.name for p in WORKSPACE.iterdir() if not p.name.startswith("."))
    return json.dumps(names) if names else "The workspace is empty."


def read_file(filename: str) -> str:
    path = safe_path(filename)
    if not path.is_file():
        return f"Error: '{filename}' does not exist in the workspace."
    return path.read_text(encoding="utf-8")


# name -> Python function (what OUR code runs)
TOOLS = {"list_files": list_files, "read_file": read_file}

# The schema is what the MODEL sees: which tools exist and how to call them.
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List the files in the workspace directory.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file in the workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string", "description": "Name of the file to read"}},
                "required": ["filename"],
            },
        },
    },
]

messages = [{"role": "system", "content": "You are a helpful assistant that can use tools to work with files in a workspace."}]


def run_tool(call) -> str:
    name = call.function.name
    try:
        args = parse_args(call.function.arguments)
    except json.JSONDecodeError:
        return "Error: the tool arguments were not valid JSON."
    print(f"  🔧 tool call: {name}({args})")
    func = TOOLS.get(name)
    if func is None:
        return f"Error: unknown tool '{name}'."
    try:
        return str(func(**args))
    except Exception as exc:
        return f"Error: {exc}"


def chat(user_input: str) -> str:
    messages.append({"role": "user", "content": user_input})

    response = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOL_SCHEMAS)
    message = response.choices[0].message

    if not message.tool_calls:                       # plain answer, nothing to run
        reply = clean(message.content)
        messages.append({"role": "assistant", "content": reply})
        return reply

    # The model asked for tools: remember what it said, run them, give back the results.
    messages.append(assistant_dict(message))
    for call in message.tool_calls:
        messages.append({"role": "tool", "tool_call_id": call.id, "content": run_tool(call)})

    # ONE more model call, then we stop, even if it wants yet another tool.
    final = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOL_SCHEMAS)
    final_message = final.choices[0].message
    reply = clean(final_message.content)
    messages.append({"role": "assistant", "content": reply})   # content only: no dangling tool calls
    if not reply and final_message.tool_calls:
        print("  (the model wants another tool call, but v1 only allows one round - see v2)")
    return reply


def main() -> None:
    print(f"v1 - tool calling with {MODEL}. Workspace: {WORKSPACE}. Type q to quit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"q", "quit", "exit"}:
            break
        if not user_input:
            continue
        try:
            print(f"\n🤖 {chat(user_input)}\n")
        except Exception as exc:
            print(f"\n⚠️  {explain_error(exc)}\n")


if __name__ == "__main__":
    main()
