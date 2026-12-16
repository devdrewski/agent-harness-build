# Agent Harness Build

Build an AI agent harness from scratch in pure Python, piece by piece. Each file adds one capability.

| File | What it adds |
|---|---|
| `v0.py` | Talk to an LLM (chat completion, message roles) |
| `v1.py` | Tool calling: `list_files` and `read_file` (one round only, on purpose) |
| `v2.py` | The agent loop + `write_file` tool |
| `v3.py` | MCP servers (time + fetch) with async/await |
| `v4.py` | Persistent memory (`memory.md` + `save_memory` tool) |
| `harness.py` | Everything together + model routing + slash commands |

`config.py` holds shared settings, `mcp_servers.json` lists the MCP servers, and `workspace/` is the only folder the file tools can touch.

## 1. Set up (Python 3.10 or newer)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
```

(If you use uv instead: `uv sync`, then run any script with `uv run harness.py`.)

## 2. Choose a model

**Option A: local and free (Ollama).** Install Ollama from ollama.com, then:
```bash
ollama pull qwen3:4b       # smaller machine: qwen3:1.7b
ollama list                # copy the exact name into LOCAL_MODEL in .env if it differs
```
The video uses a Qwen 3.5 model; set `LOCAL_MODEL` in `.env` to whichever Qwen model you pulled. Tiny models sometimes fail at tool calling; if so, use Option B.

**Option B: OpenAI.** In `.env` set `LLM_PROVIDER=openai` and `OPENAI_API_KEY=...`. Set a spending limit on your account first.

## 3. Run each version and try these prompts

```bash
python v0.py        # "Hello, how are you?"
python v1.py        # "What files are in my workspace?"  (then create a file by hand in workspace/ and ask to read it)
python v2.py        # "List all the files in my workspace and tell me the contents. Then make combined.txt with the combined contents."
python v3.py        # "What is the current time in Lagos?"  /  "Fetch https://example.com and summarise it."
python v4.py        # "Remember my name is Tim and I'm 26."  -> quit -> run again -> "What is my name and age?"
python harness.py   # /models  /model local-small  /tools  /memory  then just talk
```

Type `q` to quit v0-v4, `/quit` in the harness.

## What you should see
- v1 happily lists files, but if the model needs a second round of tools the reply is blank. That limitation is the lesson; v2 fixes it with a loop.
- v2 prints a `🔧 tool call:` line for every step and finishes with a text answer.
- v3 prints `✅ MCP server connected` for `time` and `fetch`.
- v4 writes `memory.md` and remembers across runs.

## Safety notes
- File tools cannot leave `workspace/` (see `safe_path` in `config.py`).
- The agent loop stops after 20 steps.
- `.env` and `memory.md` are git-ignored. Never commit API keys.

## Add your own tool
1. Write a Python function. 2. Add it to the tools dictionary. 3. Add its schema (name, description, parameters). In `harness.py` also add a Pydantic model for its arguments.
