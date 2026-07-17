"""Phase_02_Bench_02_Run_Benchmark.py (v2) — Fixes vs v1:

1. Prints error_rate + a sample of raw error messages so silent 100% failures
   (wrong model name registered in vLLM, wrong port, connection refused) are
   visible immediately instead of showing as "0.00% accuracy" with no context.
2. Fixes BFCL ground-truth parsing to match the REAL schema:
   ground_truth = [{"func_name": {"param": [acceptable_val1, acceptable_val2, ...]}}]
   i.e. each accepted value is a LIST of acceptable alternatives, not a scalar.
3. Fixes question parsing: BFCL "question" field is a list of turn-lists:
   [[{"role": "user", "content": "..."}]] — handled correctly now.
4. Does a pre-flight connectivity + model-name check before running any
   category, failing fast with a clear message instead of burning through
   all 4 categories with silent errors.

Usage:
    python Phase_02_Bench_02_Run_Benchmark.py \
        --port 8010 --model_name qwen2.5-1.5b-toolcall-sft \
        --bfcl_dir data/bench/bfcl --out_dir results/bench_finetuned \
        --concurrency 8 --max_tokens 512
"""
import argparse
import asyncio
import json
import os
import re
import time

import numpy as np
from openai import AsyncOpenAI

CATEGORIES = ["BFCL_v3_live_simple", "BFCL_v3_live_multiple",
              "BFCL_v3_live_parallel", "BFCL_v3_live_parallel_multiple"]

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)

SYSTEM_TEMPLATE = (
    "You are a helpful assistant. Use <think></think> to reason privately, "
    "then either call a tool with <tool_call>{{\"name\": ..., \"arguments\": {{...}}}}</tool_call> "
    "or answer directly.\n\nAvailable tools:\n{tools_json}"
)


async def preflight_check(client, model_name):
    """Fail fast and loud if the server/model isn't reachable, instead of
    burning through 4 categories collecting silent per-request errors."""
    print(f"Pre-flight check: hitting model '{model_name}' ...")
    try:
        resp = await client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": "Say OK."}],
            max_tokens=5, temperature=0.0,
        )
        text = resp.choices[0].message.content
        print(f"  OK — server responded: {text!r}")
        return True
    except Exception as e:
        print(f"  [FATAL] Pre-flight check failed: {e}")
        print(f"  Check: (1) is the vLLM server actually running on this port? "
              f"(2) does --model_name EXACTLY match the model name the server registered "
              f"(run `curl http://localhost:<port>/v1/models` to check)?")
        return False


def load_bfcl_category(bfcl_dir, category):
    data_path = os.path.join(bfcl_dir, f"{category}.json")
    answer_path = os.path.join(bfcl_dir, "possible_answer", f"{category}.json")

    questions, answers = {}, {}
    with open(data_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            questions[row["id"]] = row

    if os.path.exists(answer_path):
        with open(answer_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                # real schema: {"id": ..., "ground_truth": [{"func_name": {"param": [v1, v2]}}]}
                answers[row["id"]] = row.get("ground_truth", row.get("answer"))
    else:
        print(f"  [!] No answer file at {answer_path} — accuracy will be 0 for this category "
              f"(parse-rate and latency stats still valid).")

    return questions, answers


def extract_tool_calls(response_text):
    if response_text is None:
        return [], False
    matches = TOOL_CALL_RE.findall(response_text)
    if not matches:
        return [], True
    parsed, all_ok = [], True
    for m in matches:
        try:
            parsed.append(json.loads(m.strip()))
        except json.JSONDecodeError:
            all_ok = False
    return parsed, all_ok


def match_tool_call(predicted, ground_truth_entries):
    """Real BFCL schema: each ground_truth entry is {func_name: {param: [acceptable_values...]}}.
    predicted is {"name": ..., "arguments": {...}} (our canonical format)."""
    pred_name = predicted.get("name")
    pred_args = predicted.get("arguments", {})

    for entry in ground_truth_entries:
        if not isinstance(entry, dict) or len(entry) != 1:
            continue
        gt_name = next(iter(entry.keys()))
        if pred_name != gt_name:
            continue
        gt_params = entry[gt_name]
        ok = True
        for param, acceptable_values in gt_params.items():
            pred_val = pred_args.get(param)
            acceptable_strs = [str(v) for v in acceptable_values]
            if str(pred_val) not in acceptable_strs and "" not in acceptable_strs:
                ok = False
                break
            if str(pred_val) not in acceptable_strs and param not in pred_args and "" in acceptable_strs:
                continue  # optional param correctly omitted
        if ok:
            return True
    return False


def build_user_prompt(row):
    question_blob = row.get("question", row.get("query", ""))
    if isinstance(question_blob, list):
        flat = []
        for turn_group in question_blob:
            for turn in turn_group:
                flat.append(turn.get("content", ""))
        return "\n".join(flat)
    return str(question_blob)


async def call_model(client, model_name, system_prompt, user_prompt, max_tokens, sem):
    async with sem:
        start = time.perf_counter()
        try:
            resp = await client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max_tokens, temperature=0.0,
            )
            elapsed = time.perf_counter() - start
            text = resp.choices[0].message.content
            completion_tokens = resp.usage.completion_tokens if resp.usage else None
            return text, elapsed, completion_tokens, None
        except Exception as e:
            elapsed = time.perf_counter() - start
            return None, elapsed, None, str(e)


async def run_category(client, model_name, bfcl_dir, category, max_tokens, concurrency):
    questions, answers = load_bfcl_category(bfcl_dir, category)
    if not questions:
        print(f"  [!] No data found for {category}, skipping.")
        return None

    sem = asyncio.Semaphore(concurrency)
    ids = list(questions.keys())
    tasks = []
    for qid in ids:
        row = questions[qid]
        tools_json = json.dumps(row.get("function", row.get("tools", [])))
        system_prompt = SYSTEM_TEMPLATE.format(tools_json=tools_json)
        user_prompt = build_user_prompt(row)
        tasks.append(call_model(client, model_name, system_prompt, user_prompt, max_tokens, sem))

    results = await asyncio.gather(*tasks)

    latencies, correct, parse_ok_count, errors, total_completion_tokens = [], 0, 0, 0, 0
    error_samples, per_item_records = [], []

    for qid, (text, elapsed, ctoks, err) in zip(ids, results):
        latencies.append(elapsed)
        if err is not None:
            errors += 1
            if len(error_samples) < 3:
                error_samples.append(err)
            per_item_records.append({"id": qid, "error": err})
            continue

        total_completion_tokens += ctoks or 0
        parsed_calls, parse_ok = extract_tool_calls(text)
        if parse_ok:
            parse_ok_count += 1

        gt = answers.get(qid)
        is_correct = False
        if gt and parsed_calls:
            is_correct = any(match_tool_call(pc, gt) for pc in parsed_calls)
        if is_correct:
            correct += 1

        per_item_records.append({
            "id": qid, "latency_s": elapsed, "parse_ok": parse_ok,
            "correct": is_correct, "n_tool_calls": len(parsed_calls),
            "response_preview": (text or "")[:150],
        })

    n = len(ids)
    lat_arr = np.array(latencies)

    summary = {
        "category": category,
        "n_questions": n,
        "accuracy": correct / n if n else 0.0,
        "json_parse_success_rate": parse_ok_count / n if n else 0.0,
        "error_rate": errors / n if n else 0.0,
        "error_samples": error_samples,
        "latency_mean_s": float(lat_arr.mean()),
        "latency_p50_s": float(np.percentile(lat_arr, 50)),
        "latency_p95_s": float(np.percentile(lat_arr, 95)),
        "latency_p99_s": float(np.percentile(lat_arr, 99)),
        "total_completion_tokens": total_completion_tokens,
        "approx_tokens_per_sec": total_completion_tokens / max(sum(latencies), 1e-6),
    }
    return summary, per_item_records


async def main_async(args):
    client = AsyncOpenAI(base_url=f"http://localhost:{args.port}/v1", api_key="none")

    ok = await preflight_check(client, args.model_name)
    if not ok:
        print("\nAborting benchmark run — fix connectivity/model name and retry.")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    all_summaries = []

    for category in args.categories:
        print(f"\n=== Running category: {category} ===")
        result = await run_category(
            client, args.model_name, args.bfcl_dir, category, args.max_tokens, args.concurrency
        )
        if result is None:
            continue
        summary, per_item = result
        all_summaries.append(summary)

        print(f"  Accuracy: {summary['accuracy']:.2%} | "
              f"Parse OK: {summary['json_parse_success_rate']:.2%} | "
              f"Error rate: {summary['error_rate']:.2%} | "
              f"Latency p50/p95: {summary['latency_p50_s']:.2f}s / {summary['latency_p95_s']:.2f}s")
        if summary["error_rate"] > 0:
            print(f"  Sample errors: {summary['error_samples']}")

        with open(os.path.join(args.out_dir, f"{category}_items.jsonl"), "w") as f:
            for r in per_item:
                f.write(json.dumps(r) + "\n")

    overall = {
        "model_name": args.model_name,
        "port": args.port,
        "categories": all_summaries,
        "overall_accuracy": float(np.mean([s["accuracy"] for s in all_summaries])) if all_summaries else 0.0,
        "overall_parse_rate": float(np.mean([s["json_parse_success_rate"] for s in all_summaries])) if all_summaries else 0.0,
        "overall_error_rate": float(np.mean([s["error_rate"] for s in all_summaries])) if all_summaries else 0.0,
    }

    report_path = os.path.join(args.out_dir, "benchmark_report.json")
    with open(report_path, "w") as f:
        json.dump(overall, f, indent=2)

    print(f"\n=== OVERALL ===")
    print(f"Accuracy: {overall['overall_accuracy']:.2%}  |  "
          f"Parse rate: {overall['overall_parse_rate']:.2%}  |  "
          f"Error rate: {overall['overall_error_rate']:.2%}")
    print(f"Full report -> {report_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--bfcl_dir", default="data/bench/bfcl")
    ap.add_argument("--out_dir", default="results/bench")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max_tokens", type=int, default=512)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()