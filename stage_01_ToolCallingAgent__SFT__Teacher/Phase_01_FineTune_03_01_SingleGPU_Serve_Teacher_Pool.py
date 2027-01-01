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


def launch(model, gpu, port, dtype, gpu_mem_util, max_model_len, log_path):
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


def kill_pool(tag):
    state_path = os.path.join(STATE_DIR, f"{tag}.json")
    if not os.path.exists(state_path):
        print(f"No state file found for tag '{tag}' at {state_path}")
        sys.exit(1)
    with open(state_path) as f:
        state = json.load(f)
    try:
        os.killpg(os.getpgid(state["pid"]), 15)
        print(f"Killed PID {state['pid']} (GPU {state['gpu']}, port {state['port']})")
    except ProcessLookupError:
        print(f"PID {state['pid']} already dead.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--port", type=int, default=8010)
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

    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(STATE_DIR, exist_ok=True)
    tag = args.tag or f"teacher_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    log_path = os.path.join(LOG_DIR, f"{tag}_gpu{args.gpu}_port{args.port}.log")

    print(f"[{tag}] Launching {args.model} on GPU {args.gpu}, port {args.port}...")
    pid = launch(args.model, args.gpu, args.port, args.dtype, args.gpu_mem_util, args.max_model_len, log_path)
    print(f"  PID {pid}, log: {log_path}")

    state = {"tag": tag, "model": args.model, "gpu": args.gpu, "port": args.port, "pid": pid, "log": log_path}
    state_path = os.path.join(STATE_DIR, f"{tag}.json")
    with open(state_path, "w") as f:
        json.dump(state, f, indent=2)
    print(f"State written -> {state_path}")

    print("Waiting for server to become healthy (can take a few minutes for 14B models)...")
    ready = wait_healthy(args.port, timeout_s=args.health_timeout)
    if ready:
        print(f"\nServer READY on port {args.port}.")
        print(f"Tag for later teardown: {tag}")
    else:
        print(f"\n[!] Server did not become healthy within {args.health_timeout}s. Check log: {log_path}")
        sys.exit(1)


if __name__ == "__main__":
    main()
    
    
""" 
python Phase_01_FineTune_03_01_SingleGPU_Serve_Teacher_Pool.py --model Qwen/Qwen2.5-14B-Instruct --gpu 1 --port 8010
"""