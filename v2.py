"""v2: The agent loop.

Same as v1 plus a write_file tool and, most importantly, a LOOP: keep calling the
model and running its tools until it answers without asking for a tool.
That loop is what turns a chatbot into an agent.

Run:  python v2.py
Try:  "List all the files in my workspace and tell me the contents of them.
       Then make a new file called combined.txt with the combined contents."
"""
import json

from config import (
    WORKSPACE, assistant_dict, clean, default_model, explain_error,
    get_client, parse_args, safe_path,
)

client = get_client()
MODEL = default_model()
MAX_STEPS = 20          # safety net so a confused model cannot loop forever


# ------------------------------------------------------------------ tools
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


TOOLS = {"list_files": list_files, "read_file": read_file, "write_file": write_file}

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
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file in the workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "Name of the file to write"},
                    "content": {"type": "string", "description": "Full text to put in the file"},
                },
                "required": ["filename", "content"],
            },
        },
    },
]

messages = [{"role": "system", "content": "You are a helpful assistant that can use tools to work with files in a workspace. Keep using tools until the task is finished, then give a short final answer."}]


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

    for _ in range(MAX_STEPS):                                    # <-- the agent loop
        response = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOL_SCHEMAS)
        message = response.choices[0].message
        messages.append(assistant_dict(message))

        if not message.tool_calls:                                # no more tools wanted: final answer
            return clean(message.content)

        for call in message.tool_calls:                           # run each tool, feed results back
            messages.append({"role": "tool", "tool_call_id": call.id, "content": run_tool(call)})

    return "Stopped: the agent used too many steps without finishing."


def main() -> None:
    print(f"v2 - agent loop with {MODEL}. Workspace: {WORKSPACE}. Type q to quit.\n")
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
