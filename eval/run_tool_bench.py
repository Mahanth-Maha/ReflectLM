import argparse
import json
import os
import time
from collections import Counter

from harness.model import render_prompt
from harness.runlog import RunLogger
from harness.score import score_tool_call

PY_TO_JSON = {
    "dict": "object",
    "float": "number",
    "int": "integer",
    "str": "string",
    "bool": "boolean",
    "list": "array",
    "tuple": "array",
    "any": "string",
}

NONLIVE_CATS = [
    "BFCL_v3_simple",
    "BFCL_v3_multiple",
    "BFCL_v3_parallel",
    "BFCL_v3_parallel_multiple",
]

LIVE_CATS = [
    "BFCL_v3_live_simple",
    "BFCL_v3_live_multiple",
    "BFCL_v3_live_parallel",
    "BFCL_v3_live_parallel_multiple",
]

IRREL_CATS = [
    "BFCL_v3_irrelevance",
    "BFCL_v3_live_irrelevance",
    "BFCL_v3_live_relevance",
]


def fix_schema_types(node):
    if isinstance(node, list):
        return [fix_schema_types(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for k, v in node.items():
        if k == "type" and isinstance(v, str):
            out[k] = PY_TO_JSON.get(v.lower(), v)
        else:
            out[k] = fix_schema_types(v)
    return out


def bfcl_tools_to_openai(funcs):
    out = []
    for fn in funcs or []:
        params = fix_schema_types(fn.get("parameters") or {"type": "object", "properties": {}})
        out.append({
            "type": "function",
            "function": {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": params,
            },
        })
    return out


def bfcl_ground_truth_to_gold(gt_list):
    calls = []
    for item in gt_list or []:
        if isinstance(item, dict):
            for fname, arg_map in item.items():
                calls.append({"name": fname, "arguments": arg_map})
    return calls


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_bfcl_category(bfcl_dir, cat, limit=None):
    q_path = os.path.join(bfcl_dir, f"{cat}.json")
    if not os.path.exists(q_path):
        return []
    questions = load_jsonl(q_path)
    ans_path = os.path.join(bfcl_dir, "possible_answer", f"{cat}.json")
    ans_map = {}
    if os.path.exists(ans_path):
        for a in load_jsonl(ans_path):
            ans_map[a["id"]] = a.get("ground_truth", [])

    items = []
    for idx, q in enumerate(questions):
        if limit and idx >= limit:
            break
        raw_q = q.get("question")
        if isinstance(raw_q, list) and raw_q and isinstance(raw_q[0], list):
            msgs = raw_q[0]
        elif isinstance(raw_q, list):
            msgs = raw_q
        else:
            msgs = [{"role": "user", "content": str(raw_q)}]
        tools = bfcl_tools_to_openai(q.get("function", []))
        is_irrel = "irrelevance" in cat
        is_rel = "live_relevance" in cat
        gold = [] if is_irrel else bfcl_ground_truth_to_gold(ans_map.get(q["id"], []))
        items.append({
            "id": q.get("id", f"{cat}_{idx}"),
            "messages": msgs,
            "tools": tools,
            "gold": gold,
            "is_relevance_only": is_rel,
        })
    return items


def load_microtasks(path, limit=None):
    if not os.path.exists(path):
        return []
    rows = load_jsonl(path)
    if limit:
        rows = rows[:limit]
    items = []
    for r in rows:
        items.append({
            "id": r["id"],
            "kind": r.get("kind", ""),
            "messages": [{"role": "user", "content": r["prompt"]}],
            "tools": r["tools"],
            "gold": r["gold_calls"],
            "is_relevance_only": False,
        })
    return items


def build_vllm(model_name, max_model_len, gpu_util, dtype, quantization, language_model_only, max_num_seqs=32, enforce_eager=False):
    from transformers import AutoTokenizer
    from vllm import LLM

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    kwargs = {
        "model": model_name,
        "dtype": dtype,
        "max_model_len": max_model_len,
        "max_num_seqs": max_num_seqs,
        "gpu_memory_utilization": gpu_util,
        "enforce_eager": enforce_eager,
        "trust_remote_code": True,
    }
    if quantization:
        kwargs["quantization"] = quantization
    if language_model_only:
        kwargs["language_model_only"] = True
    try:
        llm = LLM(**kwargs)
    except TypeError:
        kwargs.pop("language_model_only", None)
        llm = LLM(**kwargs)
    return llm, tok


def run_items(llm, tok, items, adapter, enable_thinking, max_tokens):
    from vllm import SamplingParams

    prompts = [
        render_prompt(tok, it["messages"], tools=it["tools"], enable_thinking=enable_thinking)
        for it in items
    ]
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=0)
    t0 = time.time()
    outputs = llm.generate(prompts, params)
    wall = time.time() - t0

    correct = 0
    reasons = Counter()
    drift = 0
    records = []
    total_toks = 0

    for it, out in zip(items, outputs):
        cand = out.outputs[0]
        text = cand.text
        total_toks += len(cand.token_ids)
        if it["is_relevance_only"]:
            sc = score_tool_call(text, [], schemas=it["tools"], adapter=adapter)
            ok = sc["reason"] == "false_call"
            reason = "ok_called" if ok else "missed_call"
        else:
            sc = score_tool_call(text, it["gold"], schemas=it["tools"], adapter=adapter)
            ok = sc["total"] >= 0.99
            reason = sc["reason"]
        if ok:
            correct += 1
        if sc.get("format_drift"):
            drift += 1
        reasons[reason] += 1
        records.append({
            "id": it["id"],
            "ok": ok,
            "reason": reason,
            "format_drift": sc.get("format_drift", False),
            "output": text,
        })

    n = len(items)
    return {
        "n": n,
        "correct": correct,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "format_drift": drift,
        "reasons": dict(reasons),
        "wall_s": round(wall, 2),
        "completion_tokens": total_toks,
        "tok_per_s": round(total_toks / wall, 1) if wall > 0 else 0.0,
    }, records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter", default="qwen3_xml", choices=["qwen3_xml", "hermes_json"])
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--bfcl-dir", default="data/bench/bfcl")
    ap.add_argument("--micro-path", default="data/bench/harness_microtasks.jsonl")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--no-lm-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--categories", nargs="*", default=None)
    args = ap.parse_args()

    logger = RunLogger("eval", f"tool_{args.tag}", args.log_dir)
    logger.info(f"starting tool eval tag={args.tag} model={args.model} adapter={args.adapter} thinking={args.thinking}")

    cats = args.categories if args.categories else (NONLIVE_CATS + LIVE_CATS + IRREL_CATS)
    llm, tok = build_vllm(
        args.model,
        args.max_model_len,
        args.gpu_util,
        args.dtype,
        args.quantization,
        not args.no_lm_only,
        args.max_num_seqs,
        args.enforce_eager,
    )

    tag_dir = os.path.join(args.out_dir, args.tag)
    gen_dir = os.path.join(tag_dir, "generations")
    os.makedirs(gen_dir, exist_ok=True)

    cat_reports = {}
    for cat in cats:
        items = load_bfcl_category(args.bfcl_dir, cat, limit=args.limit)
        if not items:
            continue
        rep, recs = run_items(llm, tok, items, args.adapter, args.thinking, args.max_tokens)
        cat_reports[cat] = rep
        with open(os.path.join(gen_dir, f"{cat}.jsonl"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        logger.info(f"{cat:<34} {rep['accuracy']*100:5.1f}%  ({rep['correct']}/{rep['n']})  {rep['tok_per_s']} tok/s")

    micro_items = load_microtasks(args.micro_path, limit=args.limit)
    if micro_items:
        rep, recs = run_items(llm, tok, micro_items, args.adapter, args.thinking, args.max_tokens)
        cat_reports["harness_microtasks"] = rep
        with open(os.path.join(gen_dir, "harness_microtasks.jsonl"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        logger.info(f"{'harness_microtasks':<34} {rep['accuracy']*100:5.1f}%  ({rep['correct']}/{rep['n']})  {rep['tok_per_s']} tok/s")

    nonlive_vals = [cat_reports[c]["accuracy"] for c in NONLIVE_CATS if c in cat_reports]
    live_corr = sum(cat_reports[c]["correct"] for c in LIVE_CATS if c in cat_reports)
    live_n = sum(cat_reports[c]["n"] for c in LIVE_CATS if c in cat_reports)

    summary = {
        "non_live_ast_macro": round(sum(nonlive_vals) / len(nonlive_vals), 4) if nonlive_vals else None,
        "live_ast_micro": round(live_corr / live_n, 4) if live_n else None,
        "irrelevance": cat_reports["BFCL_v3_irrelevance"]["accuracy"] if "BFCL_v3_irrelevance" in cat_reports else None,
        "live_irrelevance": cat_reports["BFCL_v3_live_irrelevance"]["accuracy"] if "BFCL_v3_live_irrelevance" in cat_reports else None,
        "live_relevance": cat_reports["BFCL_v3_live_relevance"]["accuracy"] if "BFCL_v3_live_relevance" in cat_reports else None,
        "harness_microtasks": cat_reports["harness_microtasks"]["accuracy"] if "harness_microtasks" in cat_reports else None,
    }

    report = {
        "tag": args.tag,
        "model": args.model,
        "adapter": args.adapter,
        "thinking": args.thinking,
        "quantization": args.quantization,
        "summary": summary,
        "categories": cat_reports,
    }
    out_path = os.path.join(tag_dir, "tool_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(json.dumps(summary))
    logger.finish(status="ok", metrics=summary, extra={"model": args.model, "report_path": out_path})


if __name__ == "__main__":
    main()
