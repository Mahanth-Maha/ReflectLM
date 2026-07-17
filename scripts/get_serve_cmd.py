#!/usr/bin/env python
import argparse
import os
import subprocess
import sys
from datetime import datetime

import config
from utils.selectGPU import set_best_cuda_gpu

SERVER_LOGS_DIR = config.LOG_SERVER_DIR


def resolve_checkpoint(checkpoint_type: str, ep):
    if checkpoint_type == "base":
        path, name = config.get_checkpoint_base()
    elif checkpoint_type == "finetuned":
        path, name = config.get_checkpoint_finetuned(ep=ep)
    else:
        path, name = checkpoint_type, os.path.basename(checkpoint_type.rstrip("/"))
    return path, name


def build_command(model_path, served_name, port, dtype, gpu_mem_util, max_model_len, extra_args):
    cmd = [
        "vllm", "serve", model_path,
        "--served-model-name", served_name,
        "--port", str(port),
        "--dtype", dtype,
        # "--gpu-memory-utilization", str(gpu_mem_util),
        # "--max-model-len", str(max_model_len),
    ]
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def main():
    ap = argparse.ArgumentParser(description="Serve a ReflectLM checkpoint via vLLM.")
    ap.add_argument("--checkpoint", required=True,
                     help="'base', 'finetuned', or a raw path/HF hub id.")
    ap.add_argument("--ep", type=int, default=None, help="Epoch number for finetuned checkpoint (default: latest).")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu", type=int, default=None, help="Override auto-selected GPU index.")
    ap.add_argument("--served-name", default=None, help="Override served model name.")
    ap.add_argument("--log-tag", default=None, help="Custom log filename tag (default: timestamp).")
    ap.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[], help="Any extra raw args passed straight to `vllm serve`, e.g. --extra-args --enable-auto-tool-choice --tool-call-parser hermes")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    config.create_project()

    model_path, checkpoint_name = resolve_checkpoint(args.checkpoint, args.ep)
    served_name = args.served_name or checkpoint_name

    gpu = set_best_cuda_gpu(override_gpu=args.gpu, verbose=args.verbose)

    cmd = build_command(
        model_path=model_path,
        served_name=served_name,
        port=args.port,
        dtype=args.dtype,
        gpu_mem_util=args.gpu_mem_util,
        max_model_len=args.max_model_len,
        extra_args=args.extra_args,
    )

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    os.makedirs(SERVER_LOGS_DIR, exist_ok=True)
    tag = args.log_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(SERVER_LOGS_DIR, f"{served_name}_{tag}.log")

    print(f"Model path      : {model_path}")
    print(f"Served name     : {served_name}")
    print(f"GPU (physical)  : {gpu}")
    print(f"Port            : {args.port}")
    print(f"Log file        : {log_path}")
    print(f"Command         : ```\n\n")
    env_prefix = f"CUDA_VISIBLE_DEVICES={gpu} nohup "
    nohup_sufix = f" > {log_path} 2>&1 &"
    print(env_prefix + " ".join(cmd) + nohup_sufix)
    print(f"\n\n```")
    print(f"Tail            : \n```\n\ntail -f {log_path}\n\n```")
    
    

    # with open(log_path, "wb") as log_file:
    #     process = subprocess.Popen(
    #         cmd,
    #         stdout=log_file,
    #         stderr=subprocess.STDOUT,
    #         env=env,
    #         preexec_fn=os.setsid, 
    #         close_fds=True,
    #     )

    # with open(pid_path, "w") as f:
    #     f.write(str(process.pid))

    # print(f"Launched with PID {process.pid} (nohup-style, detached). PID file: {pid_path}")


if __name__ == "__main__":
    main()
    
    
"""
python -m scripts.get_serve_cmd.py --checkpoint base --gpu 1
python -m scripts.get_serve_cmd.py --checkpoint finetuned --ep 3
"""