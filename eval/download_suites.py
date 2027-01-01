import argparse
import os
import subprocess

from harness.runlog import RunLogger

BFCL_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"

BFCL_CATEGORIES = [
    "BFCL_v3_simple",
    "BFCL_v3_multiple",
    "BFCL_v3_parallel",
    "BFCL_v3_parallel_multiple",
    "BFCL_v3_live_simple",
    "BFCL_v3_live_multiple",
    "BFCL_v3_live_parallel",
    "BFCL_v3_live_parallel_multiple",
    "BFCL_v3_irrelevance",
    "BFCL_v3_live_irrelevance",
    "BFCL_v3_live_relevance",
]


def download_bfcl(out_dir, hf_bin="hf", logger=None):
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        hf_bin, "download", BFCL_REPO,
        "--type", "dataset",
        "--local-dir", out_dir,
        "--include", "BFCL_v3_*.json",
        "--include", "possible_answer/BFCL_v3_*.json",
    ]
    res = subprocess.run(cmd, check=False)
    msg = f"downloaded {BFCL_REPO} -> {out_dir}" if res.returncode == 0 else f"failed {BFCL_REPO} (code {res.returncode})"
    if logger:
        logger.info(msg)
    else:
        print(msg)
    return res.returncode == 0


def download_hf_dataset(repo_id, out_dir, hf_bin="hf", logger=None):
    os.makedirs(out_dir, exist_ok=True)
    cmd = [hf_bin, "download", repo_id, "--type", "dataset", "--local-dir", out_dir]
    res = subprocess.run(cmd, check=False)
    msg = f"downloaded {repo_id} -> {out_dir}" if res.returncode == 0 else f"failed {repo_id} (code {res.returncode})"
    if logger:
        logger.info(msg)
    else:
        print(msg)
    return res.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", default="data/bench")
    ap.add_argument("--hf-bin", default="hf")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--skip-bfcl", action="store_true")
    ap.add_argument("--skip-extra", action="store_true")
    args = ap.parse_args()

    logger = RunLogger("eval", "download_suites", args.log_dir)
    ok_all = True
    if not args.skip_bfcl:
        ok_all = download_bfcl(os.path.join(args.bench_dir, "bfcl"), args.hf_bin, logger) and ok_all
    if not args.skip_extra:
        ok_all = download_hf_dataset("Nexusflow/NexusRaven_API_evaluation", os.path.join(args.bench_dir, "nexusraven"), args.hf_bin, logger) and ok_all
        ok_all = download_hf_dataset("liminghao1630/API-Bank", os.path.join(args.bench_dir, "apibank"), args.hf_bin, logger) and ok_all
    logger.finish(status="ok" if ok_all else "partial")


if __name__ == "__main__":
    main()
