import argparse
import glob
import json
import os
import subprocess
import sys

from harness.runlog import RunLogger

QUICK_TASKS = ["gsm8k", "ifeval", "arc_challenge"]
FULL_TASKS = ["gsm8k", "ifeval", "mmlu", "arc_challenge", "hellaswag", "truthfulqa_mc2"]
GEN_TASKS = {"gsm8k", "ifeval"}

METRIC_PRIORITY = {
    "gsm8k": ["exact_match,flexible-extract", "exact_match,strict-match"],
    "ifeval": ["prompt_level_strict_acc,none", "inst_level_strict_acc,none"],
    "mmlu": ["acc,none"],
    "arc_challenge": ["acc_norm,none", "acc,none"],
    "hellaswag": ["acc_norm,none", "acc,none"],
    "truthfulqa_mc2": ["acc,none"],
}


def split_tasks(tasks):
    gen = [t for t in tasks if t in GEN_TASKS]
    loglik = [t for t in tasks if t not in GEN_TASKS]
    return gen, loglik


def build_model_args(
    model_name,
    dtype="bfloat16",
    max_model_len=8192,
    max_num_seqs=32,
    gpu_util=0.90,
    enforce_eager=True,
    language_model_only=False,
    quantization=None,
    enable_thinking=None,
):
    model_args = [
        f"pretrained={model_name}",
        f"dtype={dtype}",
        f"max_model_len={max_model_len}",
        f"max_num_seqs={max_num_seqs}",
        f"gpu_memory_utilization={gpu_util}",
        "trust_remote_code=True",
    ]
    if enforce_eager:
        model_args.append("enforce_eager=True")
    if language_model_only:
        model_args.append("language_model_only=True")
    if quantization:
        model_args.append(f"quantization={quantization}")
    if enable_thinking is not None:
        model_args.append(f"enable_thinking={enable_thinking}")
    return model_args


def build_lm_eval_cmd(py, model_args, tasks, batch_size, out_dir, apply_chat_template=False, limit=None):
    cmd = [
        py, "-m", "lm_eval",
        "--model", "vllm",
        "--model_args", ",".join(model_args),
        "--tasks", ",".join(tasks),
        "--batch_size", str(batch_size),
    ]
    if apply_chat_template:
        cmd.append("--apply_chat_template")
    cmd.extend(["--output_path", out_dir])
    if limit:
        cmd.extend(["--limit", str(limit)])
    return cmd


def extract_scores(raw_results):
    res = raw_results.get("results") or {}
    out = {}
    for task, metrics in res.items():
        if not isinstance(metrics, dict):
            continue
        keys = METRIC_PRIORITY.get(task, ["acc_norm,none", "acc,none", "exact_match,strict-match"])
        val = None
        for k in keys:
            if k in metrics and isinstance(metrics[k], (int, float)):
                val = float(metrics[k])
                break
        if val is not None:
            out[task] = round(val * 100.0, 2)
    return out


def check_collapse_alarm(current_scores, baseline_scores):
    alarms = []
    for task, base_val in (baseline_scores or {}).items():
        if task not in (current_scores or {}):
            continue
        cur_val = current_scores[task]
        drop = round(base_val - cur_val, 2)
        thresh = 2.0 if task in ("gsm8k", "ifeval") else 3.0
        if drop > thresh:
            alarms.append({
                "task": task,
                "baseline": base_val,
                "current": cur_val,
                "drop": drop,
                "threshold": thresh,
            })
    return alarms


def run_lm_eval(
    model_name,
    tag,
    out_dir="results",
    mode="quick",
    dtype="bfloat16",
    max_model_len=8192,
    max_num_seqs=32,
    gpu_util=0.90,
    enforce_eager=True,
    language_model_only=False,
    batch_size="auto",
    quantization=None,
    limit=None,
    baseline_report=None,
    python_bin=None,
    log_dir="logs",
    enable_thinking=False,
    tasks=None,
):
    logger = RunLogger("eval", f"lm_eval_{tag}", log_dir)
    selected_tasks = list(tasks) if tasks else (QUICK_TASKS if mode == "quick" else FULL_TASKS)
    gen_tasks, loglik_tasks = split_tasks(selected_tasks)
    tag_dir = os.path.join(out_dir, tag)
    raw_dir = os.path.join(tag_dir, "lm_eval_raw")
    os.makedirs(raw_dir, exist_ok=True)

    py = python_bin or sys.executable
    groups = []
    if gen_tasks:
        groups.append(("gen", gen_tasks, True, enable_thinking))
    if loglik_tasks:
        groups.append(("loglik", loglik_tasks, False, None))

    scores = {}
    for group_name, group_tasks, use_chat, group_thinking in groups:
        group_raw = os.path.join(raw_dir, group_name)
        os.makedirs(group_raw, exist_ok=True)
        model_args = build_model_args(
            model_name,
            dtype=dtype,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            gpu_util=gpu_util,
            enforce_eager=enforce_eager,
            language_model_only=language_model_only,
            quantization=quantization,
            enable_thinking=group_thinking,
        )
        cmd = build_lm_eval_cmd(
            py,
            model_args,
            group_tasks,
            batch_size,
            group_raw,
            apply_chat_template=use_chat,
            limit=limit,
        )
        logger.info(
            f"running lm_eval group={group_name} tasks={group_tasks} chat_template={use_chat} thinking={group_thinking} model={model_name}"
        )
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            logger.finish(status="failed", extra={"group": group_name, "returncode": proc.returncode})
            raise RuntimeError(f"lm_eval {group_name} exited with code {proc.returncode}")

        files = sorted(glob.glob(os.path.join(group_raw, "**", "results_*.json"), recursive=True))
        if not files:
            logger.finish(status="failed", extra={"group": group_name, "error": "no results json"})
            raise FileNotFoundError(f"no lm_eval results json found under {group_raw}")

        with open(files[-1], "r", encoding="utf-8") as f:
            raw = json.load(f)
        scores.update(extract_scores(raw))

    alarms = []
    if baseline_report and os.path.exists(baseline_report):
        with open(baseline_report, "r", encoding="utf-8") as f:
            base_data = json.load(f)
        alarms = check_collapse_alarm(scores, base_data.get("scores", {}))

    report = {
        "tag": tag,
        "model": model_name,
        "mode": mode,
        "enable_thinking": enable_thinking,
        "scores": scores,
        "collapse_alarms": alarms,
    }
    out_path = os.path.join(tag_dir, "lm_eval_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(json.dumps(scores))
    logger.finish(status="ok", metrics=scores, extra={"alarms": alarms, "report_path": out_path})
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--mode", default="quick", choices=["quick", "full"])
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--no-eager", action="store_true")
    ap.add_argument("--lm-only", action="store_true")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--batch-size", default="auto")
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--baseline-report", default=None)
    ap.add_argument("--python-bin", default=None)
    args = ap.parse_args()

    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None

    rep = run_lm_eval(
        args.model,
        args.tag,
        args.out_dir,
        args.mode,
        args.dtype,
        args.max_model_len,
        args.max_num_seqs,
        args.gpu_util,
        not args.no_eager,
        args.lm_only,
        args.batch_size,
        args.quantization,
        args.limit,
        args.baseline_report,
        args.python_bin,
        args.log_dir,
        args.thinking,
        task_list,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
