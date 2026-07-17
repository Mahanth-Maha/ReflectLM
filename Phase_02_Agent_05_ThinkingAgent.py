#!/usr/bin/env python
import json
import re
import time
from dataclasses import dataclass, field
from openai import OpenAI
from tools.tools import TOOL_SCHEMAS, execute_tool

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

SYSTEM_TEMPLATE_1 = """You are ReflectLM, A helpful assistant.

## Rules:
1. Think privately inside <think>...</think> before acting.
2. If information must be gathered, do EXACTLY ONE tool call per assistant turn using:
<tool_call>{{\"name\": \"tool_name\", \"arguments\": {{...}}}}</tool_call>
3. After receiving a <tool_result>, think again and either:
   - make the next single tool call needed, or
   - produce the final answer.
4. Never invent tool outputs.
5. solve step by step across multiple turns, if the query requires multiple tool calls, call the tools tool call by tool call, wait for response and accumate for final answer,do not final answer until all information is available.
6. When enough evidence is collected, give a concise final answer.

## IMPORTANT RULES:
- Use <think>...</think> to understand and decide the next step for tool call again or to respond final answer
- Use <tool_call>...</tool_call> multiple times but one after the other in sequence
- Never guess the tool call result, rather wait for <tool_result>...</tool_result> for requested tool
- Never use direct_answer or final_answer for think or tool call blocks 

## Available tools:
{tools_json}

Use the above tools as per requirement.
"""










SYSTEM_TEMPLATE_2 = """You are ReflectLM, a helpful resaoning based assistant that can use tools to answer questions.

## Things you Can Do
- You can think, Plan, Decide using <think>...</think> tags
- You can act, get information via calling tools <tool_call>...</tool_call> tags
- You can Respond, Conclude, Answer direclty without any tags. If no tags are present, it is considered as final answer for the query.

## Things you should not Do
- You cannot use any tags in output.
- You cannot use <tool_result>...</tool_result> for any task, it is read only from result of tool calls.
- You cannot assume information.

## How to respond, every turn:
1. First, think privately inside <think>...</think> about what you know so far and what (if anything) is still needed.
2. Then do ONE of the following, never both:
   a. If more information is needed, make EXACTLY ONE tool call:
      <tool_call>{{"name": "tool_name", "arguments": {{...}}}}</tool_call>
      Then stop and wait — do not write a final answer in the same turn.
   b. If you already have enough information, write the final answer directly (no tags, no tool call).

## Multi-turn tool use:
- Complex queries may require multiple tools, or the same tool multiple times.
- Call only one tool per turn. After you receive its <tool_result>...</tool_result>, think again in a new <think> block, then either call the next tool needed or give the final answer.
- Keep repeating this think -> tool_call -> tool_result cycle until you have everything you need. Do not give the final answer until all required information has been gathered.

## Hard constraints:
- Never fabricate or guess a tool result — only use what appears inside an actual <tool_result> block.
- Never call more than one tool in a single turn.
- Do not label your final answer with any tag (no <final_answer>, no <direct_answer>) — just write it as plain text after your last <think> block and history.
- Never ouput <tool_result>...</tool_result> blocks tags, keep it only in context to know its a response form a tool call.
- Be consistent with pairing <think> with </think> blocks and <tool_call> with </tool_call> blocks.
- Do not use any tags in final answer. 
- Use multiple <think>...</think> blocks if needed to respond. 
- Do not use <tool_result>...</tool_result> blocks. 
- Always use <think>...</think> blocks if task is still bending and for planning.


## Available tools:
{tools_json}
"""





SYSTEM_TEMPLATE = SYSTEM_TEMPLATE_2




@dataclass
class AgentTurn:
    role: str
    content: str

@dataclass
class ToolExec:
    name: str
    arguments: dict
    result: dict

@dataclass
class AgentTrace:
    turns: list = field(default_factory=list)
    tool_calls_made: list = field(default_factory=list)
    tool_results: list = field(default_factory=list)
    think_blocks: list = field(default_factory=list)
    final_answer: str = ""
    n_iterations: int = 0
    total_latency_s: float = 0.0
    error: str | None = None

class ThinkingAgent:
    def __init__(self, base_url, model_name, max_tokens=700, max_iterations=12, temperature=0.0):
        self.client = OpenAI(base_url=base_url, api_key='none')
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.system_prompt = SYSTEM_TEMPLATE.format(tools_json=json.dumps(TOOL_SCHEMAS, ensure_ascii=False))

    def _call_model(self, messages):
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return resp.choices[0].message.content or ""

    def _extract_tool_call(self, text):
        m = TOOL_CALL_RE.search(text)
        if not m:
            return None, True
        try:
            return json.loads(m.group(1).strip()), True
        except Exception:
            return None, False

    def _extract_think(self, text):
        return [t.strip() for t in THINK_RE.findall(text) if t.strip()]

    def _strip_internal(self, text):
        text = THINK_RE.sub('', text)
        text = TOOL_CALL_RE.sub('', text)
        return text.strip()

    def run(self, user_query: str, history: list | None = None):
        trace = AgentTrace()
        messages = [{"role": "system", "content": self.system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_query})
        trace.turns.append(AgentTurn('user', user_query))
        start = time.perf_counter()

        for i in range(self.max_iterations):
            trace.n_iterations = i + 1
            try:
                assistant_text = self._call_model(messages)
            except Exception as e:
                trace.error = f"Model call failed: {e}"
                break

            trace.turns.append(AgentTurn('assistant', assistant_text))
            messages.append({"role": "assistant", "content": assistant_text})
            trace.think_blocks.extend(self._extract_think(assistant_text))

            tool_call, parse_ok = self._extract_tool_call(assistant_text)
            if not parse_ok:
                trace.error = 'Malformed tool_call JSON.'
                trace.final_answer = self._strip_internal(assistant_text)
                break

            if tool_call is None:
                trace.final_answer = self._strip_internal(assistant_text)
                break

            tool_name = tool_call.get('name')
            tool_args = tool_call.get('arguments', {})
            trace.tool_calls_made.append({"name": tool_name, "arguments": tool_args})
            result = execute_tool(tool_name, tool_args)
            trace.tool_results.append(ToolExec(tool_name, tool_args, result).__dict__)
            tool_msg = f"<tool_result>{json.dumps(result, ensure_ascii=False)}</tool_result>"
            trace.turns.append(AgentTurn('tool', tool_msg))
            messages.append({"role": "user", "content": tool_msg})
        else:
            trace.error = f"Max iterations ({self.max_iterations}) reached without final answer."
            if not trace.final_answer:
                trace.final_answer = '(No final answer produced.)'

        trace.total_latency_s = time.perf_counter() - start
        return trace

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--model_name', default='qwen2.5-1.5b-finetuned-ep-001')
    ap.add_argument('--query', required=True)
    ap.add_argument('--max_iterations', type=int, default=12)
    args = ap.parse_args()

    agent = ThinkingAgent(base_url=f'http://localhost:{args.port}/v1', model_name=args.model_name, max_iterations=args.max_iterations)
    trace = agent.run(args.query)
    print('\n=== Think Blocks ===')
    print(json.dumps(trace.think_blocks, indent=2, ensure_ascii=False))
    print('\n=== Tool Calls Made ===')
    print(json.dumps(trace.tool_calls_made, indent=2, ensure_ascii=False))
    print('\n=== Tool Calls Results ===')
    print(json.dumps(trace.tool_results, indent=2, ensure_ascii=False))
    print('\n=== Final Answer ===')
    print(trace.final_answer)
    print(f"\nIterations: {trace.n_iterations} | Latency: {trace.total_latency_s:.2f}s | Error: {trace.error}")