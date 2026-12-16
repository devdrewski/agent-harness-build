"""v4: Persistent memory.

A model only knows what is inside its messages, so every new run starts from zero.
To remember things between runs we (1) give the model a save_memory tool that writes to
memory.md, and (2) load memory.md into the system prompt each time we start.

Run:  python v4.py
Try:  "Remember that my name is Tim and I am 26."   ...quit, run again...   "What is my name and age?"
"""
import json

from config import (
    MEMORY_FILE, WORKSPACE, assistant_dict, clean, default_model, explain_error,
    get_client, parse_args, safe_path,
)

client = get_client()
MODEL = default_model()
MAX_STEPS = 20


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
        "You are a helpful personal assistant with tools and persistent memory.\n"
        "When the user tells you something worth remembering (name, age, preferences, facts), "
        "call save_memory with a short note.\n\n"
        f"Here is everything you remember so far:\n{load_memory()}"
    )


# ------------------------------------------------------------------ file tools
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


TOOLS = {"list_files": list_files, "read_file": read_file, "write_file": write_file, "save_memory": save_memory}

TOOL_SCHEMAS = [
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

messages = [{"role": "system", "content": build_system_prompt()}]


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
    for _ in range(MAX_STEPS):
        response = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOL_SCHEMAS)
        message = response.choices[0].message
        messages.append(assistant_dict(message))
        if not message.tool_calls:
            return clean(message.content)
        for call in message.tool_calls:
            messages.append({"role": "tool", "tool_call_id": call.id, "content": run_tool(call)})
    return "Stopped: the agent used too many steps without finishing."


def main() -> None:
    print(f"v4 - memory with {MODEL}. Memory file: {MEMORY_FILE}. Type q to quit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"q", "quit", "exit"}:
            break
        if not user_input:
            continue
        start = len(messages)
        try:
            print(f"\n🤖 {chat(user_input)}\n")
        except Exception as exc:
            del messages[start:]
            print(f"\n⚠️  {explain_error(exc)}\n")


if __name__ == "__main__":
    main()
