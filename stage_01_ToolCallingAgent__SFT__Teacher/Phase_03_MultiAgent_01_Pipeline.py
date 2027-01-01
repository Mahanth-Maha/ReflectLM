#!/usr/bin/env python
"""Phase_03_MultiAgent_01_Pipeline.py — Multi-agent self-correcting pipeline.

Implements the Phase 3 architecture from the project plan:

    User Query -> Intent Analyzer -> Draft Generator -> Structured Critic
    -> Verification Agent (tools) -> Revision Agent -> Confidence Evaluator
    -> [loop back to Critic if low confidence] -> Refiner -> Final Answer

Every box above is the SAME deployed fine-tuned model (one vLLM/OpenAI-compatible
endpoint), called repeatedly with a different system prompt per role. This is
intentional per the project design: behavioral specialization via prompting +
fine-tuning, not separate models.

Retries: every JSON-emitting role (Intent Analyzer, Critic, Confidence
Evaluator) is called through `_call_json_role`, which retries up to
`json_retries` times with an increasingly explicit corrective instruction if
the model's output isn't valid JSON — this is the "retries" mechanism the
project plan calls for around structured-output reliability.

Loop control: the Critic -> Verification -> Revision -> Confidence cycle
repeats until either confidence >= accept_threshold or max_cycles is hit,
per the Revision Agent / Confidence Evaluator design in the plan.
"""
import argparse
import json
import re
import time
from dataclasses import dataclass, field
from openai import OpenAI
from tools.tools_v2 import TOOL_SCHEMAS, execute_tool


RESET = '\033[0m'
C_PLAN = '\033[96m'    # cyan   — planner
C_DRAFT = '\033[97m'   # white  — generator
C_CRIT = '\033[93m'    # yellow — critic
C_VERIFY = '\033[94m'  # blue   — verification
C_REV = '\033[95m'     # magenta— revision
C_CONF = '\033[92m'    # green  — confidence
C_FINAL = '\033[1;97m' # bold white — final
C_WARN = '\033[91m'    # red    — retries/errors

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


# ---------------------------------------------------------------------------
# Role system prompts
# ---------------------------------------------------------------------------

INTENT_ANALYZER_PROMPT = """You are the Intent Analyzer inside a multi-agent research assistant.
Your ONLY job is to classify the user's query. Do not answer the question.


Output EXACTLY one JSON object, nothing else, no prose, no markdown fences:
{{"task": "factual|comparison|calculation|research|conversation|other", "needs_tools": true|false, "complexity": "low|medium|high", "key_entities": ["..."]}}

Available tools:
{tools_json}

User query: {query}
"""

DRAFT_GENERATOR_PROMPT = """You are the Draft Generator, a careful junior researcher.
Answer the user's query as well as you can right now, using tools if you need real-world
or current information. Think first inside <think>...</think>, then either call one tool
with <tool_call>{{"name": "tool_name", "arguments": {{...}}}}</tool_call> and stop, or, if you
already have enough information, write your best-effort draft answer as plain text (no tags).
Keep the draft concise (3-6 sentences) — it will be reviewed and revised later, so don't overthink it.

Available tools:
{tools_json}
"""

STRUCTURED_CRITIC_PROMPT = """You are the Structured Critic. You never trust the draft. You only review, you never rewrite.
Given the user's query and a draft answer, output EXACTLY one JSON object, nothing else:
{{"missing_information": ["..."], "logic_errors": ["..."], "unsupported_claims": ["..."], "style_issues": ["..."], "overall_score": 0.0}}
overall_score is your confidence (0.0-1.0) that the draft is already correct and complete.
Use empty lists for categories with no issues. Be specific and concise in each item.

User query: {query}
Draft answer: {draft}
"""

VERIFICATION_AGENT_PROMPT = """You are the Verification Agent. Your job is to fact-check ONE specific claim from a critique
using a real tool call — never guess or assume. You will be given one unsupported claim or one
missing-information item. Think inside <think>...</think>, then call exactly one tool to check it:
<tool_call>{{"name": "tool_name", "arguments": {{...}}}}</tool_call>
If you already have enough information from earlier in this conversation to resolve the claim
without another tool call, respond with plain text starting with "VERIFIED:" or "CORRECTION:" followed
by what you found, and no tags.

Claim to verify: {claim}

Available tools:
{tools_json}
"""

REVISION_AGENT_PROMPT = """You are the Revision Agent. You improve a draft answer using the critique and verification
results provided. You cannot invent new issues — only fix the ones given to you. Do not add
meta-commentary about the review process. Output ONLY the improved final-style answer as plain text.

User query: {query}
Original draft: {draft}
Critique: {critique}
Verification findings: {verification}
"""

CONFIDENCE_EVALUATOR_PROMPT = """You are the Confidence Evaluator. Given the user's query and the current revised answer,
decide if it is ready to ship. Output EXACTLY one JSON object, nothing else:
{{"confidence": 0.0, "accept": true|false, "reason": "..."}}

User query: {query}
Revised answer: {revised}
"""

REFINER_PROMPT = """You are the Refiner. Polish the accepted answer for tone, clarity, and conciseness without
changing any facts or adding new claims. Output ONLY the final polished answer as plain text,
no tags, no meta-commentary, no headers.

Query: {query}
Accepted answer: {answer}
"""


@dataclass
class CycleLog:
    cycle: int
    draft: str = ""
    critique: dict = field(default_factory=dict)
    verification_notes: list = field(default_factory=list)
    revised: str = ""
    confidence: dict = field(default_factory=dict)


@dataclass
class PipelineTrace:
    intent: dict = field(default_factory=dict)
    cycles: list = field(default_factory=list)
    final_answer: str = ""
    n_cycles_used: int = 0
    json_retries_used: int = 0
    tool_calls_made: list = field(default_factory=list)
    total_latency_s: float = 0.0
    error: str | None = None


class MultiAgentPipeline:
    def __init__(self, base_url, model_name, max_cycles=3, json_retries=2,
                 accept_threshold=0.75, max_tokens=700, temperature=0.0, verbose=True):
        self.client = OpenAI(base_url=base_url, api_key='none')
        self.model_name = model_name
        self.max_cycles = max_cycles
        self.json_retries = json_retries
        self.accept_threshold = accept_threshold
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.verbose = verbose
        self._tools_json = json.dumps(TOOL_SCHEMAS, ensure_ascii=False)

    # -- low level -----------------------------------------------------

    def _call(self, system_prompt, user_content=None, extra_messages=None, max_tokens=None):
        messages = [{"role": "system", "content": system_prompt}]
        if extra_messages:
            messages.extend(extra_messages)
        if user_content is not None:
            messages.append({"role": "user", "content": user_content})
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=max_tokens or self.max_tokens,
            temperature=self.temperature,
        )
        return resp.choices[0].message.content or ""

    def _call_json_role(self, prompt_template, trace: PipelineTrace, **fmt_kwargs):
        """Call a role that must return exactly one JSON object. Retries with an
        increasingly explicit corrective nudge if parsing fails."""
        base_prompt = prompt_template.format(**fmt_kwargs)
        last_raw = ""
        for attempt in range(self.json_retries + 1):
            prompt = base_prompt
            if attempt > 0:
                prompt += (f"\n\nREMINDER: your previous reply was not valid JSON. "
                           f"Output ONLY the JSON object, no prose, no markdown fences, no extra text.")
            raw = self._call(prompt)
            last_raw = raw
            m = JSON_BLOCK_RE.search(raw)
            if m:
                try:
                    return json.loads(m.group(0)), raw
                except Exception:
                    pass
            trace.json_retries_used += 1
            if self.verbose:
                print(f"{C_WARN}[JSON RETRY {attempt+1}/{self.json_retries}] Failed to parse: {raw[:120]!r}{RESET}")
        return None, last_raw

    def _extract_think(self, text):
        return [t.strip() for t in THINK_RE.findall(text) if t.strip()]

    def _extract_tool_call(self, text):
        m = TOOL_CALL_RE.search(text)
        if not m:
            return None, True
        try:
            return json.loads(m.group(1).strip()), True
        except Exception:
            return None, False

    def _strip_internal(self, text):
        text = THINK_RE.sub('', text)
        text = TOOL_CALL_RE.sub('', text)
        return text.strip()

    # -- roles -----------------------------------------------------------

    def run_intent_analyzer(self, query, trace: PipelineTrace):
        data, raw = self._call_json_role(INTENT_ANALYZER_PROMPT, trace, query=query,tools_json=self._tools_json)
        if data is None:
            data = {"task": "other", "needs_tools": True, "complexity": "medium", "key_entities": []}
        if self.verbose:
            print(f"{C_PLAN}[INTENT]{RESET} {json.dumps(data, ensure_ascii=False)}")
        return data

    def run_draft_generator(self, query, trace: PipelineTrace, max_tool_hops=6):
        """Draft generator can call a handful of tools itself before producing prose."""
        system_prompt = DRAFT_GENERATOR_PROMPT.format(tools_json=self._tools_json)
        messages = [{"role": "user", "content": query}]
        for _ in range(max_tool_hops):
            text = self._call(system_prompt, extra_messages=messages)
            messages.append({"role": "assistant", "content": text})
            think = self._extract_think(text)
            if self.verbose:
                for t in think:
                    print(f"{C_DRAFT}[DRAFT-THINK]{RESET} {t}")
            tool_call, ok = self._extract_tool_call(text)
            if not ok or tool_call is None:
                return self._strip_internal(text)
            name, args = tool_call.get("name"), tool_call.get("arguments", {}) or {}
            result = execute_tool(name, args)
            trace.tool_calls_made.append({"role": "draft_generator", "name": name, "arguments": args, "result": result})
            if self.verbose:
                print(f"{C_DRAFT}[DRAFT-TOOL]{RESET} {name}({args}) -> {result}")
            messages.append({"role": "user", "content": f"<tool_result>{json.dumps(result, ensure_ascii=False)}</tool_result>"})
        return self._strip_internal(messages[-1]["content"]) if messages else ""

    def run_structured_critic(self, query, draft, trace: PipelineTrace):
        data, raw = self._call_json_role(STRUCTURED_CRITIC_PROMPT, trace, query=query, draft=draft)
        if data is None:
            data = {"missing_information": [], "logic_errors": [], "unsupported_claims": [],
                     "style_issues": [], "overall_score": 0.5}
        if self.verbose:
            print(f"{C_CRIT}[CRITIC]{RESET} {json.dumps(data, ensure_ascii=False)}")
        return data

    def run_verification_agent(self, claim, trace: PipelineTrace, max_tool_hops=3):
        system_prompt = VERIFICATION_AGENT_PROMPT.format(claim=claim, tools_json=self._tools_json)
        messages = []
        for _ in range(max_tool_hops):
            text = self._call(system_prompt, extra_messages=messages)
            messages.append({"role": "assistant", "content": text})
            tool_call, ok = self._extract_tool_call(text)
            if not ok or tool_call is None:
                return self._strip_internal(text)
            name, args = tool_call.get("name"), tool_call.get("arguments", {}) or {}
            result = execute_tool(name, args)
            trace.tool_calls_made.append({"role": "verification_agent", "name": name, "arguments": args, "result": result})
            if self.verbose:
                print(f"{C_VERIFY}[VERIFY-TOOL]{RESET} {name}({args}) -> {result}")
            messages.append({"role": "user", "content": f"<tool_result>{json.dumps(result, ensure_ascii=False)}</tool_result>"})
        return "VERIFIED: (max tool hops reached, using best available info)"

    def run_revision_agent(self, query, draft, critique, verification_notes):
        verification_str = "\n".join(f"- {n}" for n in verification_notes) if verification_notes else "(none needed)"
        prompt = REVISION_AGENT_PROMPT.format(
            query=query, draft=draft,
            critique=json.dumps(critique, ensure_ascii=False),
            verification=verification_str,
        )
        text = self._call(prompt)
        revised = self._strip_internal(text)
        if self.verbose:
            print(f"{C_REV}[REVISED]{RESET} {revised}")
        return revised

    def run_confidence_evaluator(self, query, revised, trace: PipelineTrace):
        data, raw = self._call_json_role(CONFIDENCE_EVALUATOR_PROMPT, trace, query=query, revised=revised)
        if data is None:
            data = {"confidence": 0.5, "accept": False, "reason": "Could not parse confidence evaluator output."}
        if self.verbose:
            print(f"{C_CONF}[CONFIDENCE]{RESET} {json.dumps(data, ensure_ascii=False)}")
        return data

    def run_refiner(self, query, answer):
        prompt = REFINER_PROMPT.format(query=query, answer=answer)
        text = self._call(prompt)
        polished = self._strip_internal(text)
        if self.verbose:
            print(f"{C_FINAL}[REFINED]{RESET} {polished}")
        return polished

    # -- orchestration ----------------------------------------------------

    def run(self, query: str) -> PipelineTrace:
        trace = PipelineTrace()
        start = time.perf_counter()

        trace.intent = self.run_intent_analyzer(query, trace)

        draft = self.run_draft_generator(query, trace)
        current_answer = draft

        for cycle_idx in range(1, self.max_cycles + 1):
            if self.verbose:
                print(f"\n--- Cycle {cycle_idx}/{self.max_cycles} ---")
            log = CycleLog(cycle=cycle_idx, draft=current_answer)

            critique = self.run_structured_critic(query, current_answer, trace)
            log.critique = critique

            claims_to_check = list(critique.get("unsupported_claims") or []) + list(critique.get("missing_information") or [])
            verification_notes = []
            for claim in claims_to_check[:3]:
                note = self.run_verification_agent(claim, trace)
                verification_notes.append(f"{claim} -> {note}")
            log.verification_notes = verification_notes

            revised = self.run_revision_agent(query, current_answer, critique, verification_notes)
            log.revised = revised
            current_answer = revised

            confidence = self.run_confidence_evaluator(query, revised, trace)
            log.confidence = confidence
            trace.cycles.append(log)
            trace.n_cycles_used = cycle_idx

            score = confidence.get("confidence", 0)
            accept = confidence.get("accept", False)
            if accept or score >= self.accept_threshold:
                if self.verbose:
                    print(f"{C_CONF}[ACCEPTED]{RESET} confidence={score} at cycle {cycle_idx}")
                break
        else:
            if self.verbose:
                print(f"{C_WARN}[MAX CYCLES REACHED]{RESET} shipping best available answer.")

        trace.final_answer = self.run_refiner(query, current_answer)
        trace.total_latency_s = time.perf_counter() - start
        return trace


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--model_name', default='qwen2.5-1.5b-finetuned-ep-002')
    ap.add_argument('--query', required=True)
    ap.add_argument('--max_cycles', type=int, default=5)
    ap.add_argument('--json_retries', type=int, default=3)
    ap.add_argument('--accept_threshold', type=float, default=0.75)
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()

    pipeline = MultiAgentPipeline(
        base_url=f'http://localhost:{args.port}/v1',
        model_name=args.model_name,
        max_cycles=args.max_cycles,
        json_retries=args.json_retries,
        accept_threshold=args.accept_threshold,
        verbose=not args.quiet,
    )
    trace = pipeline.run(args.query)

    print('\n=== Final Answer ===')
    print(trace.final_answer)
    print(f"\nCycles used: {trace.n_cycles_used} | JSON retries: {trace.json_retries_used} | "
          f"Tool calls: {len(trace.tool_calls_made)} | Latency: {trace.total_latency_s:.2f}s | Error: {trace.error}")