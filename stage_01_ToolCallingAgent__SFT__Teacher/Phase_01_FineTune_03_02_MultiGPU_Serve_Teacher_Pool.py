#!/usr/bin/env python

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import requests

LOG_DIR = "logs/server"
STATE_DIR = "logs/server/.state"


def launch_one(model, gpu, port, dtype, gpu_mem_util, max_model_len, log_path):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cmd = [
        "vllm", "serve", model,
        "--port", str(port),
        "--dtype", dtype,
        "--gpu-memory-utilization", str(gpu_mem_util),
        "--max-model-len", str(max_model_len),
    ]
    log_file = open(log_path, "wb")
    proc = subprocess.Popen(
        cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env,
        preexec_fn=os.setsid, close_fds=True,
    )
    return proc.pid


def wait_healthy(port, timeout_s=600, poll_every=5):
    url = f"http://localhost:{port}/v1/models"
    start = time.time()
    while time.time() - start < timeout_s:
        try:
            r = requests.get(url, timeout=3)
            if r.status_code == 200:
                return True
        except requests.exceptions.RequestException:
            pass
        time.sleep(poll_every)
    return False


def launch_pool(args):
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(STATE_DIR, exist_ok=True)
    tag = args.tag or f"teacher_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    state = {"tag": tag, "model": args.model, "instances": []}
    print(f"[{tag}] Launching {len(args.gpus)} instances of {args.model}...")

    for i, gpu in enumerate(args.gpus):
        port = args.base_port + i
        log_path = os.path.join(LOG_DIR, f"{tag}_gpu{gpu}_port{port}.log")
        pid = launch_one(args.model, gpu, port, args.dtype, args.gpu_mem_util, args.max_model_len, log_path)
        print(f"  GPU {gpu} -> port {port}, PID {pid}, log: {log_path}")
        state["instances"].append({"gpu": gpu, "port": port, "pid": pid, "log": log_path})

    state_path = os.path.join(STATE_DIR, f"{tag}.json")
    with open(state_path, "w") as f:
        json.dump(state, f, indent=2)
    print(f"State written -> {state_path}")

    print("Waiting for all instances to become healthy (this can take a few minutes for 14B models)...")
    all_ready = True
    for inst in state["instances"]:
        ready = wait_healthy(inst["port"], timeout_s=args.health_timeout)
        status = "READY" if ready else "TIMEOUT"
        print(f"  port {inst['port']} (GPU {inst['gpu']}): {status}")
        all_ready = all_ready and ready

    if all_ready:
        print(f"\nAll {len(state['instances'])} teacher instances are healthy.")
        print(f"Ports: {[inst['port'] for inst in state['instances']]}")
        print(f"Tag for later teardown: {tag}")
    else:
        print("\n[!] Some instances failed to become healthy. Check logs in", LOG_DIR)
        sys.exit(1)

    return tag, [inst["port"] for inst in state["instances"]]


def kill_pool(tag):
    state_path = os.path.join(STATE_DIR, f"{tag}.json")
    if not os.path.exists(state_path):
        print(f"No state file found for tag '{tag}' at {state_path}")
        sys.exit(1)
    with open(state_path) as f:
        state = json.load(f)
    for inst in state["instances"]:
        try:
            os.killpg(os.getpgid(inst["pid"]), 15)
            print(f"Killed PID {inst['pid']} (GPU {inst['gpu']}, port {inst['port']})")
        except ProcessLookupError:
            print(f"PID {inst['pid']} already dead.")
    print(f"Teardown complete for tag '{tag}'.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--base_port", type=int, default=8010)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--gpu_mem_util", type=float, default=0.85)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--health_timeout", type=int, default=600)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--kill", action="store_true")
    args = ap.parse_args()

    if args.kill:
        if not args.tag:
            print("--kill requires --tag <tag_used_at_launch>")
            sys.exit(1)
        kill_pool(args.tag)
        return

    launch_pool(args)


if __name__ == "__main__":
    main()
    
    
"""
Usage:
python Phase_01_FineTune_03_02_MultiGPU_Serve_Teacher_Pool.py \
    --model Qwen/Qwen2.5-14B-Instruct \
    --gpus 0 1 2 3 \
    --base_port 8010 \
    --dtype bfloat16 \
    --tag teacher_TAG

# to stop all instances:
    python Phase_01_FineTune_03_02_MultiGPU_Serve_Teacher_Pool.py --kill --tag teacher_TAG
"""