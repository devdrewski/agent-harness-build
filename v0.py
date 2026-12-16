"""v0: Talking to the LLM (the 'brain').

An LLM only predicts text: text in, text out. This script sends your message to a
model and prints the reply. No tools yet.

Run:  python v0.py        (type q to quit)
"""
from config import clean, default_model, explain_error, get_client

client = get_client()
MODEL = default_model()

# The message list IS the conversation. Roles: system, user, assistant (and tool, from v1 on).
messages = [{"role": "system", "content": "You are a helpful personal assistant."}]


def chat(user_input: str) -> str:
    """Send one user message, return the model's text reply."""
    messages.append({"role": "user", "content": user_input})
    response = client.chat.completions.create(model=MODEL, messages=messages)
    reply = clean(response.choices[0].message.content)
    messages.append({"role": "assistant", "content": reply})
    return reply


def main() -> None:
    print(f"v0 - plain chat with {MODEL}. Type q to quit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"q", "quit", "exit"}:
            break
        if not user_input:
            continue
        try:
            print(f"\n🤖 {chat(user_input)}\n")
        except Exception as exc:
            messages.pop()                      # drop the message that failed
            print(f"\n⚠️  {explain_error(exc)}\n")


if __name__ == "__main__":
    main()
