#!/usr/bin/env python
import json
import re
import time
from dataclasses import dataclass, field

from openai import OpenAI

from tools.tools import TOOL_SCHEMAS, execute_tool

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

SYSTEM_TEMPLATE = (
    "You are a helpful assistant. Use <think></think> to reason privately, "
    "then either call a tool with <tool_call>{{\"name\": ..., \"arguments\": {{...}}}}</tool_call> "
    "or answer directly.\n\nAvailable tools:\n{tools_json}"
)


@dataclass
class AgentTurn:
    role: str
    content: str


@dataclass
class AgentTrace:
    turns: list = field(default_factory=list)
    tool_calls_made: list = field(default_factory=list)
    tool_calls_result: list = field(default_factory=list)
    final_answer: str = ""
    n_iterations: int = 0
    total_latency_s: float = 0.0
    error: str = None


class Agent:
    def __init__(self, base_url, model_name, tool_schemas=None, max_tokens=512,
                 max_iterations=4, temperature=0.0):
        self.client = OpenAI(base_url=base_url, api_key="none")
        self.model_name = model_name
        self.tool_schemas = tool_schemas or TOOL_SCHEMAS
        self.max_tokens = max_tokens
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.system_prompt = SYSTEM_TEMPLATE.format(tools_json=json.dumps(self.tool_schemas))

    def _call_model(self, messages):
        resp = self.client.chat.completions.create(
            model=self.model_name, messages=messages,
            max_tokens=self.max_tokens, temperature=self.temperature,
        )
        return resp.choices[0].message.content

    def _extract_tool_call(self, text):
        matches = TOOL_CALL_RE.findall(text)
        if not matches:
            return None, True
        try:
            return json.loads(matches[0].strip()), True
        except json.JSONDecodeError:
            return None, False

    def run(self, user_query: str, history: list = None) -> AgentTrace:
        """history: optional list of prior {"role","content"} turns (already
        cleaned of <think>/<tool_call> tags) to support multi-turn chat."""
        trace = AgentTrace()
        messages = [{"role": "system", "content": self.system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_query})
        trace.turns.append(AgentTurn("user", user_query))

        start = time.perf_counter()
        for i in range(self.max_iterations):
            trace.n_iterations = i + 1
            try:
                response_text = self._call_model(messages)
            except Exception as e:
                trace.error = f"Model call failed: {e}"
                break

            messages.append({"role": "assistant", "content": response_text})
            trace.turns.append(AgentTurn("assistant", response_text))

            tool_call, parse_ok = self._extract_tool_call(response_text)

            if not parse_ok:
                trace.error = "Model emitted malformed tool_call JSON."
                trace.final_answer = re.sub(THINK_RE, "", response_text).strip()
                break

            if tool_call is None:
                trace.final_answer = re.sub(THINK_RE, "", response_text).strip()
                break

            tool_name = tool_call.get("name")
            tool_args = tool_call.get("arguments", {})
            trace.tool_calls_made.append({"name": tool_name, "arguments": tool_args})

            tool_result = execute_tool(tool_name, tool_args)
            tool_result_str = json.dumps(tool_result)
            trace.tool_calls_result.append({"name": tool_name, "arguments": tool_args, "result":tool_result})

            tool_turn_content = f"<tool_result>{tool_result_str}</tool_result>"
            messages.append({"role": "user", "content": tool_turn_content})
            trace.turns.append(AgentTurn("tool", tool_turn_content))
        else:
            trace.error = trace.error or f"Max iterations ({self.max_iterations}) reached without final answer."
            if not trace.final_answer:
                trace.final_answer = "(I could not reach a final answer within the iteration limit.)"

        trace.total_latency_s = time.perf_counter() - start
        return trace

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model_name", default="qwen2.5-1.5b-finetuned-ep-001")
    ap.add_argument("--query", default=None)
    args = ap.parse_args()

    agent = Agent(base_url=f"http://localhost:{args.port}/v1", model_name=args.model_name)
    queries = [
        # "What's the weather in Bengaluru right now?",
        # "What are the latest papers on topic Machine unlearning?",
        "What's weather at Bengaluru, Anantapur, ooty, and chennai what is the difference in temperature?",
        # "What is Virat kohil's current century stats?",
        # "What is Rohit Sharma's current century stats?",
        # "What is the summary of attention is all you need paper?",
    ]
    if args.query is None:
        for q, query in enumerate(queries):
            print('*'*100)
            print(f'QUERY {q +1 }')
            print('*'*100)
            trace = agent.run(query)
            print(f"\n=== Query ===\n{query}")
            # print(f"\n=== Tool Calls Made ===\n{json.dumps(trace.tool_calls_made, indent=2)}")
            print(f"\n=== Tool Calls Results ===\n{json.dumps(trace.tool_calls_result, indent=2)}\n\n")
            print(f"\n=== Final Answer ===\n{trace.final_answer}")
            print(f"\nIterations: {trace.n_iterations} | Latency: {trace.total_latency_s:.2f}s | Error: {trace.error}\n\n\n")
    else:
        trace = agent.run(args.query)

        # print(f"\n=== Tool Calls Made ===\n{json.dumps(trace.tool_calls_made, indent=2)}")
        print(f"\n=== Tool Calls Results ===\n{json.dumps(trace.tool_calls_result, indent=2)}\n\n")
        print(f"\n=== Final Answer ===\n{trace.final_answer}")
        print(f"\nIterations: {trace.n_iterations} | Latency: {trace.total_latency_s:.2f}s | Error: {trace.error}\n\n\n")
    print('\n---------------DONE.\n')