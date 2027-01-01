#!/usr/bin/env python
import argparse
import json
import re

from stage01_ToolCallingAgent__CPT.Phase_02_Agent_02_Orchestrator import Agent, THINK_RE

RESET_COLOR = "\033[0m"
USER_COLOR = "\033[96m"
BOT_COLOR = "\033[92m"
TOOL_COLOR = "\033[93m"
DIM = "\033[2m"


def print_banner(model_name):
    print(f"{DIM}{'=' * 60}{RESET_COLOR}")
    print(f"{BOT_COLOR}ReflectLM Chat{RESET_COLOR} — model: {model_name}")
    print(f"{DIM}Type your message, or /reset, /history, /exit{RESET_COLOR}")
    print(f"{DIM}{'=' * 60}{RESET_COLOR}\n")


def strip_think(text):
    return re.sub(THINK_RE, "", text).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model_name", default="qwen2.5-1.5b-finetuned-ep-001")
    ap.add_argument("--max_iterations", type=int, default=4)
    ap.add_argument("--max_history_turns", type=int, default=10, help="Max number of past user+assistant turn pairs to keep in context.")
    args = ap.parse_args()

    agent = Agent(
        base_url=f"http://localhost:{args.port}/v1",
        model_name=args.model_name,
        max_iterations=args.max_iterations,
    )

    history = []  # list of {"role": "user"/"assistant", "content": ...} — clean, no <think>/<tool_call>
    print_banner(args.model_name)

    while True:
        try:
            user_input = input(f"{USER_COLOR}You:{RESET_COLOR} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue

        if user_input == "/exit":
            print("Goodbye!")
            break
        if user_input == "/reset":
            history = []
            print(f"{DIM}(conversation history cleared){RESET_COLOR}\n")
            continue
        if user_input == "/history":
            print(json.dumps(history, indent=2))
            continue

        trimmed_history = history[-(args.max_history_turns * 2):]

        trace = agent.run(user_input, history=trimmed_history)

        for call in trace.tool_calls_made:
            print(f"{TOOL_COLOR}  [tool] {call['name']}({json.dumps(call['arguments'])}){RESET_COLOR}")

        if trace.error and not trace.final_answer:
            print(f"{TOOL_COLOR}  [warning] {trace.error}{RESET_COLOR}")

        print(f"{BOT_COLOR}Bot:{RESET_COLOR} {trace.final_answer}\n")

        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": trace.final_answer})


if __name__ == "__main__":
    main()