import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone


NON_LIVE_AST = ["BFCL_v3_simple", "BFCL_v3_multiple", "BFCL_v3_parallel", "BFCL_v3_parallel_multiple"]
LIVE_AST = ["BFCL_v3_live_simple", "BFCL_v3_live_multiple", "BFCL_v3_live_parallel", "BFCL_v3_live_parallel_multiple"]
IRRELEVANCE = ["BFCL_v3_irrelevance", "BFCL_v3_live_irrelevance"]
RELEVANCE = ["BFCL_v3_live_relevance"]
ALL_CATEGORIES = NON_LIVE_AST + LIVE_AST + IRRELEVANCE + RELEVANCE

REFLECT_SYSTEM = (
    "You are a helpful assistant. Use <think></think> to reason privately, "
    "then either call a tool with <tool_call>{{\"name\": ..., \"arguments\": {{...}}}}</tool_call> "
    "or answer directly.\n\nAvailable tools:\n{tools_json}"
)
NOTHINK_SYSTEM = (
    "You are a helpful assistant. Do not explain your reasoning. If a tool is needed, reply only with "
    "<tool_call>{{\"name\": ..., \"arguments\": {{...}}}}</tool_call> (one block per call). "
    "If none of the tools fit the request, answer directly without calling a tool.\n\nAvailable tools:\n{tools_json}"
)
TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array"}


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_category(bfcl_dir, cat):
    data_path = os.path.join(bfcl_dir, f"{cat}.json")
    if not os.path.exists(data_path):
        sys.exit(f"missing data file {data_path}; run Phase_01_FineTune_07_BFCL_BenchMark_01_Download.py")
    rows = read_jsonl(data_path)
    answers = {}
    if cat in NON_LIVE_AST + LIVE_AST:
        ans_path = os.path.join(bfcl_dir, "possible_answer", f"{cat}.json")
        if not os.path.exists(ans_path):
            sys.exit(f"missing answer file {ans_path}")
        ans_rows = read_jsonl(ans_path)
        if len(ans_rows) != len(rows):
            sys.exit(f"{cat}: {len(rows)} questions but {len(ans_rows)} answers")
        for q, a in zip(rows, ans_rows):
            if q["id"].split("-")[0] != a["id"].split("-")[0]:
                sys.exit(f"{cat}: question {q['id']} does not line up with answer {a['id']}")
            answers[q["id"]] = a["ground_truth"]
    return rows, answers


def to_json_schema(node):
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k == "type" and isinstance(v, str):
                if v == "any":
                    continue
                out[k] = TYPE_MAP.get(v, v)
            else:
                out[k] = to_json_schema(v)
        return out
    if isinstance(node, list):
        return [to_json_schema(x) for x in node]
    return node


def build_messages(row, style):
    turns = [t for group in row["question"] for t in group]
    extra_system = "\n".join(t["content"] for t in turns if t["role"] == "system")
    convo = [{"role": t["role"], "content": t["content"]} for t in turns if t["role"] != "system"]
    if style == "native":
        if extra_system:
            convo = [{"role": "system", "content": extra_system}] + convo
        return convo, [{"type": "function", "function": to_json_schema(f)} for f in row["function"]]
    template = NOTHINK_SYSTEM if style == "nothink" else REFLECT_SYSTEM
    system = template.format(tools_json=json.dumps(row["function"]))
    if extra_system:
        system = extra_system + "\n\n" + system
    return [{"role": "system", "content": system}] + convo, None


def render_prompts(tokenizer, rows, style, template_kwargs):
    prompts = []
    for row in rows:
        messages, tools = build_messages(row, style)
        kwargs = dict(tokenize=False, add_generation_prompt=True, **template_kwargs)
        if tools is not None:
            kwargs["tools"] = tools
        prompts.append(tokenizer.apply_chat_template(messages, **kwargs))
    return prompts


def generate_vllm(model, prompts, args):
    from vllm import LLM, SamplingParams

    import inspect

    kwargs = dict(model=model, dtype="bfloat16", max_model_len=args.max_model_len,
                  gpu_memory_utilization=args.gpu_mem, seed=args.seed, enable_prefix_caching=True)
    if "enable_extensible_kv_cache" in inspect.signature(LLM.__init__).parameters:
        kwargs["enable_extensible_kv_cache"] = False
    llm = LLM(**kwargs)
    tok = llm.get_tokenizer()
    budget = args.max_model_len - args.max_tokens
    keep = [i for i, p in enumerate(prompts) if len(tok(p, add_special_tokens=False).input_ids) <= budget]
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=args.seed)
    t0 = time.perf_counter()
    outs = llm.generate([prompts[i] for i in keep], sp)
    wall = time.perf_counter() - t0
    results = [None] * len(prompts)
    for i, o in zip(keep, outs):
        results[i] = (o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason)
    return results, wall


def generate_endpoint(prompts, args):
    import concurrent.futures as cf

    from openai import OpenAI

    client = OpenAI(base_url=args.endpoint, api_key=args.api_key)

    def one(p):
        r = client.completions.create(model=args.served_name, prompt=p, max_tokens=args.max_tokens, temperature=0.0, seed=args.seed)
        return r.choices[0].text, r.usage.completion_tokens if r.usage else 0, r.choices[0].finish_reason

    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(args.concurrency) as ex:
        results = list(ex.map(one, prompts))
    return results, time.perf_counter() - t0


def score(cat, rows, answers, results, loose):
    from utils.bfcl_ast import check_calls, parse_tool_calls

    records, correct, reasons = [], 0, {}
    for row, res in zip(rows, results):
        if res is None:
            ok, why, text, ntok, finish, calls = False, "prompt_too_long", None, 0, None, []
        else:
            text, ntok, finish = res
            calls, n_blocks, n_bad = parse_tool_calls(text, loose=loose)
            if cat in IRRELEVANCE:
                ok, why = (not calls), ("abstained" if not calls else "called_tool")
            elif cat in RELEVANCE:
                ok, why = bool(calls), ("called_tool" if calls else "no_call")
            else:
                ok, why = check_calls(calls, answers[row["id"]], row["function"])
                if not ok and why == "no_call" and n_bad:
                    why = "invalid_json"
        correct += ok
        reasons[why] = reasons.get(why, 0) + 1
        records.append({"id": row["id"], "correct": ok, "reason": why, "calls": calls,
                        "completion_tokens": ntok, "finish_reason": finish, "output": text})
    n = len(rows)
    return {"category": cat, "n": n, "correct": correct, "accuracy": correct / n if n else 0.0,
            "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1]))}, records


def aggregate(cats):
    by = {c["category"]: c for c in cats}

    def macro(names):
        xs = [by[c]["accuracy"] for c in names if c in by]
        return sum(xs) / len(xs) if len(xs) == len(names) else None

    def micro(names):
        got = [by[c] for c in names if c in by]
        if len(got) != len(names):
            return None
        return sum(c["correct"] for c in got) / sum(c["n"] for c in got)

    return {
        "non_live_ast_macro": macro(NON_LIVE_AST),
        "live_ast_micro": micro(LIVE_AST),
        "live_ast_macro": macro(LIVE_AST),
        "irrelevance": by.get("BFCL_v3_irrelevance", {}).get("accuracy"),
        "live_irrelevance": by.get("BFCL_v3_live_irrelevance", {}).get("accuracy"),
        "live_relevance": by.get("BFCL_v3_live_relevance", {}).get("accuracy"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prompt-style", choices=["reflect", "native", "nothink"], default="reflect")
    ap.add_argument("--categories", nargs="+", default=ALL_CATEGORIES)
    ap.add_argument("--bfcl-dir", default="data/bench/bfcl")
    ap.add_argument("--out-root", default="benchmarks")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--template-kwargs", default="{}")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--served-name", default=None)
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--rescore-only", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    bad = [c for c in args.categories if c not in ALL_CATEGORIES]
    if bad:
        sys.exit(f"unknown categories {bad}")
    loaded = {c: load_category(args.bfcl_dir, c) for c in args.categories}
    if args.limit:
        loaded = {c: (rows[: args.limit], ans) for c, (rows, ans) in loaded.items()}

    out_dir = os.path.join(args.out_root, args.tag)
    tkw = json.loads(args.template_kwargs)
    spans = {}
    if args.rescore_only:
        prev = json.load(open(os.path.join(out_dir, "benchmark_report.json")))
        wall = prev["throughput"]["wall_s"]
        results = []
        for c, (rows, _) in loaded.items():
            start = len(results)
            gens = read_jsonl(os.path.join(out_dir, "generations", f"{c}.jsonl"))
            if [g["id"] for g in gens] != [r["id"] for r in rows]:
                sys.exit(f"{c}: saved generations do not line up with questions")
            results.extend((g["output"], g["completion_tokens"], g["finish_reason"]) if g["output"] is not None else None for g in gens)
            spans[c] = (start, len(results))
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
        flat = []
        for c, (rows, _) in loaded.items():
            start = len(flat)
            flat.extend(render_prompts(tokenizer, rows, args.prompt_style, tkw))
            spans[c] = (start, len(flat))
        print(f"{len(flat)} prompts over {len(loaded)} categories", flush=True)
        if args.endpoint:
            results, wall = generate_endpoint(flat, args)
        else:
            results, wall = generate_vllm(args.model, flat, args)

    gen_dir = os.path.join(out_dir, "generations")
    os.makedirs(gen_dir, exist_ok=True)
    loose = args.prompt_style == "native"
    cats = []
    for c, (rows, answers) in loaded.items():
        a, b = spans[c]
        summary, records = score(c, rows, answers, results[a:b], loose)
        cats.append(summary)
        with open(os.path.join(gen_dir, f"{c}.jsonl"), "w") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{c:<34} {summary['accuracy']:7.2%}  n={summary['n']:<5} {summary['reasons']}", flush=True)

    total_tokens = sum(r[1] for r in results if r)
    report = {
        "tag": args.tag,
        "model": args.model,
        "prompt_style": args.prompt_style,
        "template_kwargs": tkw,
        "backend": "endpoint" if args.endpoint else "vllm-offline",
        "scorer": "reflectlm strict AST (utils/bfcl_ast.py), not the official bfcl-eval",
        "sampling": {"temperature": 0.0, "max_tokens": args.max_tokens, "seed": args.seed},
        "max_model_len": args.max_model_len,
        "limit": args.limit,
        "summary": aggregate(cats),
        "categories": cats,
        "throughput": {"wall_s": wall, "completion_tokens": total_tokens,
                       "aggregate_tok_per_s": total_tokens / wall if wall else None},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(os.path.join(out_dir, "benchmark_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report["summary"], indent=2))
    print(f"report -> {out_dir}/benchmark_report.json")


if __name__ == "__main__":
    main()
