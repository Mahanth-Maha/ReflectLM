import argparse
import json
import os
import subprocess
import sys

from harness.runlog import RunLogger


def fmt_pct(val, scale=100.0):
    if val is None:
        return "-"
    return f"{val * scale:.1f}"


def build_results_markdown(results_dir="results"):
    tags = sorted(
        d for d in os.listdir(results_dir)
        if os.path.isdir(os.path.join(results_dir, d))
    ) if os.path.exists(results_dir) else []

    header = [
        "# Evaluation Results",
        "",
        "| Tag | Model | Non-Live AST | Live AST | Irrel. | Live Irrel. | Micro-tasks | GSM8K | IFEval | MMLU | ARC-C | HellaSwag | TruthfulQA | Alarms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = []
    for tag in tags:
        tdir = os.path.join(results_dir, tag)
        t_path = os.path.join(tdir, "tool_report.json")
        g_path = os.path.join(tdir, "lm_eval_report.json")
        if not (os.path.exists(t_path) or os.path.exists(g_path)):
            continue
        t_data = {}
        if os.path.exists(t_path):
            with open(t_path, encoding="utf-8") as f:
                t_data = json.load(f)
        g_data = {}
        if os.path.exists(g_path):
            with open(g_path, encoding="utf-8") as f:
                g_data = json.load(f)
        model = t_data.get("model") or g_data.get("model") or ""
        ts = t_data.get("summary") or {}
        gs = g_data.get("scores") or {}
        alarms = len(g_data.get("collapse_alarms") or [])

        rows.append(
            f"| {tag} | {model} | {fmt_pct(ts.get('non_live_ast_macro'))} | "
            f"{fmt_pct(ts.get('live_ast_micro'))} | {fmt_pct(ts.get('irrelevance'))} | "
            f"{fmt_pct(ts.get('live_irrelevance'))} | {fmt_pct(ts.get('harness_microtasks'))} | "
            f"{fmt_pct(gs.get('gsm8k'), 1.0)} | {fmt_pct(gs.get('ifeval'), 1.0)} | "
            f"{fmt_pct(gs.get('mmlu'), 1.0)} | {fmt_pct(gs.get('arc_challenge'), 1.0)} | "
            f"{fmt_pct(gs.get('hellaswag'), 1.0)} | {fmt_pct(gs.get('truthfulqa_mc2'), 1.0)} | {alarms} |"
        )
    return "\n".join(header + rows) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter", default="qwen3_xml", choices=["qwen3_xml", "hermes_json"])
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--mode", default="quick", choices=["quick", "full"])
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--lm-only", action="store_true")
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--baseline-tag", default=None)
    ap.add_argument("--skip-tool", action="store_true")
    ap.add_argument("--skip-lm-eval", action="store_true")
    ap.add_argument("--python-bin", default=None)
    args = ap.parse_args()

    logger = RunLogger("eval", f"all_{args.tag}", args.log_dir)
    py = args.python_bin or sys.executable

    if not args.skip_tool:
        cmd = [
            py, "-m", "eval.run_tool_bench",
            "--model", args.model,
            "--tag", args.tag,
            "--adapter", args.adapter,
            "--out-dir", args.out_dir,
            "--log-dir", args.log_dir,
            "--dtype", args.dtype,
            "--max-model-len", str(args.max_model_len),
            "--max-num-seqs", str(args.max_num_seqs),
            "--gpu-util", str(args.gpu_util),
        ]
        if args.enforce_eager:
            cmd.append("--enforce-eager")
        if args.thinking:
            cmd.append("--thinking")
        if args.quantization:
            cmd.extend(["--quantization", args.quantization])
        if args.lm_only:
            cmd.append("--lm-only")
        if args.limit:
            cmd.extend(["--limit", str(args.limit)])
        logger.info("running eval.run_tool_bench")
        subprocess.run(cmd, check=True)

    if not args.skip_lm_eval:
        cmd = [
            py, "-m", "eval.run_lm_eval",
            "--model", args.model,
            "--tag", args.tag,
            "--mode", args.mode,
            "--out-dir", args.out_dir,
            "--log-dir", args.log_dir,
            "--dtype", args.dtype,
            "--max-model-len", str(args.max_model_len),
            "--max-num-seqs", str(args.max_num_seqs),
            "--gpu-util", str(args.gpu_util),
            "--python-bin", py,
        ]
        if args.quantization:
            cmd.extend(["--quantization", args.quantization])
        if args.thinking:
            cmd.append("--thinking")
        if args.lm_only:
            cmd.append("--lm-only")
        if args.limit:
            cmd.extend(["--limit", str(args.limit)])
        if args.baseline_tag:
            cmd.extend(["--baseline-report", os.path.join(args.out_dir, args.baseline_tag, "lm_eval_report.json")])
        logger.info("running eval.run_lm_eval")
        subprocess.run(cmd, check=True)

    md = build_results_markdown(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    md_path = os.path.join(args.out_dir, "RESULTS.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    logger.info(f"updated {md_path}")
    logger.finish(status="ok", extra={"results_md": md_path})
    print(md)


if __name__ == "__main__":
    main()
