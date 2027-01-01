import json
import os
from datetime import datetime, timezone

from harness.env import PaperEnv
from harness.log import TrajectoryLogger


def run_suite(store, tasks, policy_fn, out_dir, tag, model_id="", adapter="qwen3_xml", score_fn=None):
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "trajectories.jsonl")
    if os.path.exists(log_path):
        os.remove(log_path)
    logger = TrajectoryLogger(log_path)

    scores = []
    for task in tasks:
        env = PaperEnv(store=store, adapter=adapter)
        messages, tools = env.reset(task)
        done = False
        while not done:
            out = policy_fn(messages, tools, task)
            if isinstance(out, tuple):
                text, tok_ids = out
            else:
                text, tok_ids = out, None
            _, done, _ = env.step(text, token_ids=tok_ids)
            messages = list(env.messages)
        traj = env.trajectory(model_id=model_id)
        if score_fn:
            traj["score"] = score_fn(traj, task)
            scores.append(traj["score"]["total"])
        logger.log(traj)

    report = {
        "tag": tag,
        "model_id": model_id,
        "n": len(tasks),
        "mean_score": round(sum(scores) / len(scores), 4) if scores else None,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    report_path = os.path.join(out_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def compare_runs(report_paths):
    rows = []
    for p in report_paths:
        with open(p, "r", encoding="utf-8") as f:
            rows.append(json.load(f))
    lines = ["| Tag | Model | N | Mean Score |", "| --- | --- | ---: | ---: |"]
    for r in rows:
        sc = "" if r.get("mean_score") is None else f"{r['mean_score']:.4f}"
        lines.append(f"| {r.get('tag', '')} | {r.get('model_id', '')} | {r.get('n', 0)} | {sc} |")
    return "\n".join(lines)
