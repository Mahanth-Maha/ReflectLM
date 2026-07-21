#!/usr/bin/env python
"""Phase_03_MultiAgent_02_chatbot.py — Plan-first multi-agent pipeline.

Unlike Phase_03_MultiAgent_01 (draft -> critic -> revise -> confidence loop),
this version plans the whole task up front, then executes and verifies each
planned step before moving to the next:

    User Query
        │
        ▼
     Planner                       (JSON plan: ordered steps + done_criteria)
        │
        ▼
    ┌─── for each STEP-K in the plan ──────────────────────────────┐
    │        │                                                     │
    │        ▼                                                     │
    │   Research Agent (Gather)  <──────┐   (tool calls, collects  │
    │        │                          │    real evidence)        │
    │        ▼                          │                          │
    │   Critic (on gather)  ── not matched, retry a few times ─────┘
    │        │ matched
    │        ▼
    │   Verification Agent   ── step not complete, retry with context ─┐
    │        │ step complete                                          │
    │        └──────────────────────────────────────────────────────┘ (loop back to Gather)
    └────────────────────────────────────────────────────────────────┘
        │  (all steps done)
        ▼
    Global Verifier                (did we actually satisfy the ORIGINAL query?)
        │
        ▼
     Refiner                        (plain text, formats the final answer)

Every agent except the Refiner speaks ONLY in <think>...</think> reasoning
followed by either a <tool_call>...</tool_call> (Research Agent only) or
exactly one JSON object — never free prose. The Refiner is the one agent
that produces plain text, since it's the only output the user actually reads.

This file is intentionally verbose: every agent's turn gets its own
color-coded, bold-labeled header, its think block(s), any tool call/result,
and its structured output printed distinctly — read top to bottom like a
chat transcript between agents. Run with --quiet to suppress this and only
see the final answer + summary.

Usage:
    # one-shot
    python Phase_03_MultiAgent_02_chatbot.py --port 8000 \\
        --model_name qwen2.5-1.5b-finetuned-ep-002 \\
        --query "What are the ways to finetune LLMs with less parameters, \\
                  and what are the research papers supporting the claims?"

    # interactive chat mode (omit --query)
    python Phase_03_MultiAgent_02_chatbot.py --port 8000 \\
        --model_name qwen2.5-1.5b-finetuned-ep-002
"""
import argparse
import json
import re
import time
from dataclasses import dataclass, field, asdict
from openai import OpenAI
from tools.tools_v2 import TOOL_SCHEMAS, execute_tool


# ---------------------------------------------------------------------------
# Colors — every agent gets one fixed, bold color so its turns are visually
# distinct at a glance no matter how long the transcript gets.
# ---------------------------------------------------------------------------
RESET      = '\033[0m'
C_SYS      = '\033[2;37m'   # dim grey   — pipeline/system notices
C_STEP     = '\033[1;36m'   # bold cyan  — step dividers
C_PLANNER  = '\033[1;96m'   # bold bright cyan — planner
C_GATHER   = '\033[1;33m'   # bold orange/yellow — research agent (gather)
C_CRITIC   = '\033[1;93m'   # bold yellow — critic on gather
C_VERIFY   = '\033[1;94m'   # bold blue   — per-step verification agent
C_GLOBAL   = '\033[1;35m'   # bold magenta— global verifier
C_REFINE   = '\033[1;97m'   # bold white  — refiner / final answer
C_WARN     = '\033[1;91m'   # bold red    — retries / errors / nudges

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


# ---------------------------------------------------------------------------
# Role prompts. Every role below except the Refiner MUST reply only in
# <think>...</think> plus either a <tool_call>...</tool_call> (Gather only)
# or exactly one JSON object — this is stated explicitly in each prompt.
# ---------------------------------------------------------------------------

PLANNER_PROMPT = """You are the Planner. You do not answer the user's query yourself and you do not call tools.
Think inside <think>...</think> about what real information is needed to fully answer the query and in
what order, using only the tools listed below. Then output EXACTLY one JSON object, nothing else, no
prose, no markdown fences:
{{"goal": "...", "steps": [{{"step_id": 1, "description": "...", "suggested_tools": ["tool_name"], "done_criteria": "..."}}]}}
Keep the plan to 2-5 steps. Each step must be small enough for another agent to complete with a
handful of tool calls. done_criteria must state, concretely and checkably, how another agent — who
cannot see your reasoning — can tell the step is actually finished.

Available tools:
{tools_json}

User query: {query}
"""

GATHER_PROMPT = """You are the Research Agent (Gather). You execute ONE plan step using real tool calls only —
never invent findings. Think inside <think>...</think>, then call exactly one tool:
<tool_call>{{"name": "tool_name", "arguments": {{...}}}}</tool_call>
Keep calling tools, one per turn, until you believe the done_criteria below is satisfied, or you've
genuinely exhausted reasonable options with these tools. Then, instead of a tool call, output EXACTLY
one JSON object, nothing else:
{{"step_id": {step_id}, "collected": [{{"source": "tool_name", "info": "..."}}], "notes": "..."}}
Every item in "collected" must trace back to an actual tool result you received — do not pad it with
anything you did not get from a tool.

Step {step_id} description: {step_description}
Done criteria: {done_criteria}
Extra context from a previous review (address this if not empty): {extra_context}

Available tools:
{tools_json}
"""

CRITIC_PROMPT = """You are the Critic reviewing the Research Agent's work for one plan step. You never gather
anything yourself and you never rewrite the findings. Think inside <think>...</think>, then output
EXACTLY one JSON object, nothing else:
{{"matches_step": true|false, "missing": ["..."], "notes": "..."}}
matches_step must be true only if the findings below genuinely satisfy the done_criteria — not just
"tools were called". Be specific in "missing": each item should be something the Gather agent can
concretely act on next round.

Step description: {step_description}
Done criteria: {done_criteria}
Research Agent's findings: {gathered}
"""

VERIFICATION_PROMPT = """You are the Verification Agent for one plan step. Think inside <think>...</think>, then
output EXACTLY one JSON object, nothing else:
{{"step_complete": true|false, "reason": "...", "carry_forward_context": "..."}}
step_complete must be true only if done_criteria is genuinely satisfied by the findings and critique
below — the critic's own "matches_step" is informative but not automatically decisive; check the
findings yourself. If false, carry_forward_context must tell the Research Agent precisely what to
try differently on the next attempt (leave it "" if step_complete is true).

Step description: {step_description}
Done criteria: {done_criteria}
Research Agent's findings: {gathered}
Critic's verdict: {critique}
"""

GLOBAL_VERIFIER_PROMPT = """You are the Global Verifier. All plan steps have been marked complete individually —
your job is to check whether the ORIGINAL user query has actually been answered end-to-end, not just
whether each step's narrow done_criteria was met. Think inside <think>...</think>, then output EXACTLY
one JSON object, nothing else:
{{"achieved": true|false, "gaps": ["..."], "summary": "..."}}

Original user query: {query}
Plan goal: {goal}
All step findings: {all_findings}
"""

REFINER_PROMPT = """You are the Refiner — the only agent whose output the user actually reads. Read the plan,
every step's findings, and the global verification below, then write the final answer to the user's
original query. Format it the way the query asks to be formatted (e.g. a ranked list). Only use facts
present in the findings below — do not invent anything, and do not add meta-commentary about agents,
steps, or the pipeline itself. If the global verifier noted real gaps, you may briefly and naturally
acknowledge what's uncertain, but do not dump the raw gap list. Plain text / markdown only, no tags.

User query: {query}
Plan goal: {goal}
All step findings: {all_findings}
Global verification: {global_verification}
"""


# ---------------------------------------------------------------------------
# Trace objects — captures everything for --trace_out debugging.
# ---------------------------------------------------------------------------

@dataclass
class Hop:
    hop_index: int
    raw_output: str = ""
    think: list = field(default_factory=list)
    tool_call: dict | None = None
    tool_result: object = None


@dataclass
class AgentTurn:
    turn_no: int
    role: str
    step_id: int | None = None
    hops: list = field(default_factory=list)
    parsed_json: dict | None = None
    final_text: str = ""
    retries: int = 0
    latency_s: float = 0.0


@dataclass
class StepResult:
    step_id: int
    description: str = ""
    done_criteria: str = ""
    gather_critic_rounds: list = field(default_factory=list)   # [{"gathered":..,"critique":..}, ...]
    verification: dict = field(default_factory=dict)
    retries_used: int = 0
    final_gathered: dict = field(default_factory=dict)


@dataclass
class PipelineTrace:
    plan: dict = field(default_factory=dict)
    steps: list = field(default_factory=list)          # list[StepResult]
    global_verification: dict = field(default_factory=dict)
    final_answer: str = ""
    turns: list = field(default_factory=list)           # list[AgentTurn], full chronological log
    tool_calls_made: list = field(default_factory=list)
    json_retries_used: int = 0
    total_latency_s: float = 0.0
    error: str | None = None

    def to_json(self):
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


class PlannedMultiAgentPipeline:
    def __init__(self, base_url, model_name,
                 max_gather_critic_rounds=2, max_gather_hops=4, max_step_retries=1,
                 json_retries=2, max_tokens=700, temperature=0.0, verbose=True):
        self.client = OpenAI(base_url=base_url, api_key='none')
        self.model_name = model_name
        self.max_gather_critic_rounds = max_gather_critic_rounds
        self.max_gather_hops = max_gather_hops
        self.max_step_retries = max_step_retries
        self.json_retries = json_retries
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.verbose = verbose
        self._tools_json = json.dumps(TOOL_SCHEMAS, ensure_ascii=False)
        self._turn_no = 0

    # -- low level -----------------------------------------------------------

    def _call(self, system_prompt, extra_messages=None):
        messages = [{"role": "system", "content": system_prompt}]
        if extra_messages:
            messages.extend(extra_messages)
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return resp.choices[0].message.content or ""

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

    def _try_parse_json(self, text):
        m = JSON_BLOCK_RE.search(text)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except Exception:
            return None

    # -- chat-transcript formatting -------------------------------------------

    def _turn_header(self, label, color, subtitle=None):
        self._turn_no += 1
        if self.verbose:
            bar = '─' * 66
            sub = f"  ({subtitle})" if subtitle else ""
            print(f"\n{color}{bar}\n\u25b6 {label}{sub}   [turn {self._turn_no}]\n{bar}{RESET}")

    def _step_header(self, step_id, total, description):
        if self.verbose:
            bar = '=' * 66
            print(f"\n{C_STEP}{bar}\n STEP {step_id}/{total}: {description}\n{bar}{RESET}")

    def _print_think(self, color, text):
        if self.verbose:
            print(f"{color}  think \u203a{RESET} {text}")

    def _print_tool(self, color, name, args, result):
        if self.verbose:
            print(f"{color}  tool  \u203a{RESET} {name}({args})")
            print(f"{color}  result\u203a{RESET} {result}")

    def _print_json(self, color, data):
        if self.verbose:
            print(f"{color}  json  \u203a{RESET} {json.dumps(data, ensure_ascii=False)}")

    def _print_text(self, color, text):
        if self.verbose:
            print(f"{color}  text  \u203a{RESET} {text}")

    def _print_note(self, text, color=C_SYS):
        if self.verbose:
            print(f"{color}  · {text}{RESET}")

    # -- generic agent runners ------------------------------------------------
    # (1) _run_json_no_tools: think -> exactly one JSON object, with retries.
    #     Used by Planner, Critic, Verification Agent, Global Verifier.
    # (2) _run_gather: think -> tool_call (loop) -> exactly one JSON summary.
    #     Used only by the Research Agent (Gather).
    # (3) _run_text: single free-text call. Used only by the Refiner.

    def _run_json_no_tools(self, label, color, prompt_text, trace, step_id=None):
        turn = AgentTurn(turn_no=self._turn_no, role=label, step_id=step_id)
        t0 = time.perf_counter()
        for attempt in range(self.json_retries + 1):
            prompt = prompt_text
            if attempt > 0:
                prompt += ("\n\nREMINDER: your previous reply was not valid JSON. "
                           "Output ONLY the JSON object, no prose, no markdown fences, no extra text.")
            raw = self._call(prompt)
            think = self._extract_think(raw)
            for t in think:
                self._print_think(color, t)
            hop = Hop(hop_index=attempt, raw_output=raw, think=think)
            turn.hops.append(hop)
            data = self._try_parse_json(self._strip_internal(raw))
            if data is not None:
                turn.parsed_json = data
                self._print_json(color, data)
                turn.latency_s = time.perf_counter() - t0
                trace.turns.append(turn)
                return data
            trace.json_retries_used += 1
            turn.retries += 1
            self._print_note(f"[retry {attempt + 1}/{self.json_retries}] not valid JSON: {raw[:120]!r}", C_WARN)
        turn.latency_s = time.perf_counter() - t0
        trace.turns.append(turn)
        return None

    def _run_gather(self, label, color, system_prompt, trace, step_id=None):
        turn = AgentTurn(turn_no=self._turn_no, role=label, step_id=step_id)
        t0 = time.perf_counter()
        messages = []
        for hop_idx in range(self.max_gather_hops):
            raw = self._call(system_prompt, extra_messages=messages)
            messages.append({"role": "assistant", "content": raw})
            think = self._extract_think(raw)
            for t in think:
                self._print_think(color, t)
            tool_call, ok = self._extract_tool_call(raw)
            hop = Hop(hop_index=hop_idx, raw_output=raw, think=think)

            if ok and tool_call is not None:
                name = tool_call.get("name")
                args = tool_call.get("arguments", {}) or {}
                result = execute_tool(name, args)
                hop.tool_call, hop.tool_result = tool_call, result
                turn.hops.append(hop)
                self._print_tool(color, name, args, result)
                trace.tool_calls_made.append({"role": label, "step_id": step_id, "name": name,
                                               "arguments": args, "result": result})
                messages.append({"role": "user",
                                  "content": f"<tool_result>{json.dumps(result, ensure_ascii=False)}</tool_result>"})
                continue

            data = self._try_parse_json(self._strip_internal(raw))
            turn.hops.append(hop)
            if data is not None:
                turn.parsed_json = data
                self._print_json(color, data)
                turn.latency_s = time.perf_counter() - t0
                trace.turns.append(turn)
                return data

            self._print_note("no tool call or JSON detected, nudging model", C_WARN)
            messages.append({"role": "user", "content": (
                "REMINDER: respond with exactly one <tool_call>...</tool_call>, or, if you are done, "
                "exactly one JSON object with your findings — nothing else.")})

        fallback = {"step_id": step_id, "collected": [], "notes": "max tool hops reached without a structured summary"}
        turn.parsed_json = fallback
        turn.latency_s = time.perf_counter() - t0
        trace.turns.append(turn)
        self._print_note("max tool hops reached, returning best-effort empty findings", C_WARN)
        return fallback

    def _run_text(self, label, color, prompt_text, trace, step_id=None):
        turn = AgentTurn(turn_no=self._turn_no, role=label, step_id=step_id)
        t0 = time.perf_counter()
        raw = self._call(prompt_text)
        think = self._extract_think(raw)
        for t in think:
            self._print_think(color, t)
        turn.hops.append(Hop(hop_index=0, raw_output=raw, think=think))
        final_text = self._strip_internal(raw)
        turn.final_text = final_text
        self._print_text(color, final_text)
        turn.latency_s = time.perf_counter() - t0
        trace.turns.append(turn)
        return final_text

    # -- orchestration ---------------------------------------------------------

    def run(self, query: str) -> PipelineTrace:
        trace = PipelineTrace()
        self._turn_no = 0
        t0 = time.perf_counter()

        # 1. Planner
        self._turn_header("PLANNER", C_PLANNER)
        planner_prompt = PLANNER_PROMPT.format(tools_json=self._tools_json, query=query)
        plan = self._run_json_no_tools("PLANNER", C_PLANNER, planner_prompt, trace)
        if not plan or not plan.get("steps"):
            self._print_note("planner failed to produce a usable plan, falling back to a single step", C_WARN)
            plan = {"goal": query,
                    "steps": [{"step_id": 1, "description": query, "suggested_tools": [],
                               "done_criteria": "the query has been answered with real, tool-grounded evidence"}]}
        trace.plan = plan
        steps = plan.get("steps", [])
        total_steps = len(steps)

        all_findings = []
        for step in steps:
            step_id = step.get("step_id")
            description = step.get("description", "")
            done_criteria = step.get("done_criteria", "")
            self._step_header(step_id, total_steps, description)

            extra_context = ""
            step_retries = 0
            gathered, critique = {}, {}
            gc_rounds_log = []

            while True:
                for gc_round in range(1, self.max_gather_critic_rounds + 1):
                    self._turn_header("RESEARCH AGENT (GATHER)", C_GATHER, subtitle=f"step {step_id}, round {gc_round}")
                    gather_prompt = GATHER_PROMPT.format(
                        tools_json=self._tools_json, step_id=step_id,
                        step_description=description, done_criteria=done_criteria,
                        extra_context=extra_context or "(none)",
                    )
                    gathered = self._run_gather("GATHER", C_GATHER, gather_prompt, trace, step_id=step_id)

                    self._turn_header("CRITIC (on gather)", C_CRITIC,
                                       subtitle=f"step {step_id}, round {gc_round}")
                    critic_prompt = CRITIC_PROMPT.format(
                        step_description=description, done_criteria=done_criteria,
                        gathered=json.dumps(gathered, ensure_ascii=False),
                    )
                    critique = self._run_json_no_tools("CRITIC", C_CRITIC, critic_prompt, trace, step_id=step_id)
                    if critique is None:
                        critique = {"matches_step": False, "missing": [], "notes": "critic failed to parse"}
                    gc_rounds_log.append({"gathered": gathered, "critique": critique})

                    if critique.get("matches_step"):
                        break
                    extra_context = "; ".join(critique.get("missing") or []) or critique.get("notes", "")

                self._turn_header("VERIFICATION AGENT", C_VERIFY, subtitle=f"step {step_id}")
                verify_prompt = VERIFICATION_PROMPT.format(
                    step_description=description, done_criteria=done_criteria,
                    gathered=json.dumps(gathered, ensure_ascii=False),
                    critique=json.dumps(critique, ensure_ascii=False),
                )
                verification = self._run_json_no_tools("VERIFY", C_VERIFY, verify_prompt, trace, step_id=step_id)
                if verification is None:
                    verification = {"step_complete": True, "reason": "verification failed to parse; proceeding",
                                     "carry_forward_context": ""}

                if verification.get("step_complete") or step_retries >= self.max_step_retries:
                    break
                step_retries += 1
                extra_context = verification.get("carry_forward_context", "")
                self._print_note(f"step {step_id} not complete, retrying whole step "
                                  f"({step_retries}/{self.max_step_retries})", C_WARN)

            status = "\u2713 complete" if verification.get("step_complete") else "\u26a0 moved on without full verification"
            self._print_note(f"STEP {step_id} {status} (retries used: {step_retries})",
                              C_STEP if verification.get("step_complete") else C_WARN)

            step_result = StepResult(step_id=step_id, description=description, done_criteria=done_criteria,
                                      gather_critic_rounds=gc_rounds_log, verification=verification,
                                      retries_used=step_retries, final_gathered=gathered)
            trace.steps.append(step_result)
            all_findings.append({"step_id": step_id, "description": description,
                                  "gathered": gathered, "verification": verification})

        # 2. Global Verifier
        self._turn_header("GLOBAL VERIFIER", C_GLOBAL)
        all_findings_str = json.dumps(all_findings, ensure_ascii=False)
        global_prompt = GLOBAL_VERIFIER_PROMPT.format(
            query=query, goal=plan.get("goal", query), all_findings=all_findings_str,
        )
        global_verification = self._run_json_no_tools("GLOBAL", C_GLOBAL, global_prompt, trace)
        if global_verification is None:
            global_verification = {"achieved": True, "gaps": [], "summary": "global verifier failed to parse"}
        trace.global_verification = global_verification

        # 3. Refiner (only agent that speaks plain text)
        self._turn_header("REFINER", C_REFINE)
        refine_prompt = REFINER_PROMPT.format(
            query=query, goal=plan.get("goal", query), all_findings=all_findings_str,
            global_verification=json.dumps(global_verification, ensure_ascii=False),
        )
        trace.final_answer = self._run_text("REFINE", C_REFINE, refine_prompt, trace)
        trace.total_latency_s = time.perf_counter() - t0
        return trace


def _print_summary(trace: PipelineTrace):
    achieved = trace.global_verification.get("achieved")
    mark = "\u2713" if achieved else "\u26a0"
    print(f"\n{C_SYS}{mark} global verifier: achieved={achieved} | "
          f"steps: {len(trace.steps)} | tool calls: {len(trace.tool_calls_made)} | "
          f"json retries: {trace.json_retries_used} | latency: {trace.total_latency_s:.2f}s{RESET}")
    if trace.global_verification.get("gaps"):
        print(f"{C_WARN}  gaps noted by global verifier: {trace.global_verification['gaps']}{RESET}")

    print(f"\n\n\n{C_REFINE}{'=' * 66}\n FINAL ANSWER\n{'=' * 66}{RESET}\n\n")
    print(trace.final_answer)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--model_name', default='qwen2.5-1.5b-finetuned-ep-002')
    ap.add_argument('--query', default=None, help='Single query to run. Omit to enter interactive chat mode.')
    ap.add_argument('--max_gather_critic_rounds', type=int, default=2)
    ap.add_argument('--max_gather_hops', type=int, default=4)
    ap.add_argument('--max_step_retries', type=int, default=1)
    ap.add_argument('--json_retries', type=int, default=2)
    ap.add_argument('--trace_out', default=None,
                     help='Path to dump the full structured trace as JSON for offline debugging. '
                          'In chat mode, each turn is written to "<trace_out>.turnN.json".')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()

    pipeline = PlannedMultiAgentPipeline(
        base_url=f'http://localhost:{args.port}/v1',
        model_name=args.model_name,
        max_gather_critic_rounds=args.max_gather_critic_rounds,
        max_gather_hops=args.max_gather_hops,
        max_step_retries=args.max_step_retries,
        json_retries=args.json_retries,
        verbose=not args.quiet,
    )

    def _dump(trace, path):
        with open(path, 'w') as f:
            f.write(trace.to_json())
        print(f"\n{C_SYS}[trace] written to {path}{RESET}")

    if args.query:
        trace = pipeline.run(args.query)
        _print_summary(trace)
        if args.trace_out:
            _dump(trace, args.trace_out)
    else:
        print(f"{C_REFINE}ReflectLM multi-agent chat — type 'exit' or 'quit' to stop.{RESET}")
        turn_no = 0
        while True:
            try:
                user_query = input(f"\n{C_REFINE}You \u203a{RESET} ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_query:
                continue
            if user_query.lower() in ('exit', 'quit'):
                break
            turn_no += 1
            trace = pipeline.run(user_query)
            _print_summary(trace)
            if args.trace_out:
                _dump(trace, f"{args.trace_out}.turn{turn_no}.json")