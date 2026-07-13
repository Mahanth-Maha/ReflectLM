#!/usr/bin/env python
import argparse
import json
import os

FILES = ["apigen.jsonl", "openmathreasoning_tir.jsonl", "openhermes.jsonl"]


def check_file(path):
    if not os.path.exists(path):
        return {"exists": False}

    size_mb = round(os.path.getsize(path) / (1024 * 1024), 2)
    n_lines = 0
    n_bad_lines = 0
    first_row = None

    with open(path, "r") as f:
        for i, line in enumerate(f):
            n_lines += 1
            try:
                row = json.loads(line)
                if first_row is None:
                    first_row = row
            except json.JSONDecodeError:
                n_bad_lines += 1

    return {
        "exists": True,
        "size_mb": size_mb,
        "n_lines": n_lines,
        "n_bad_lines": n_bad_lines,
        "columns": list(first_row.keys()) if first_row else None,
        "sample": {k: (str(v)[:120] + "..." if len(str(v)) > 120 else v)
                   for k, v in list(first_row.items())[:5]} if first_row else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="data/raw")
    args = ap.parse_args()

    print(f"{'File':<32}{'Exists':<8}{'Size(MB)':<10}{'Rows':<10}{'BadLines':<10}")
    print("-" * 70)
    report = {}
    for fname in FILES:
        path = os.path.join(args.raw_dir, fname)
        result = check_file(path)
        report[fname] = result
        print(f"{fname:<32}{str(result['exists']):<8}"
              f"{result.get('size_mb', '-'):<10}{result.get('n_lines', '-'):<10}"
              f"{result.get('n_bad_lines', '-'):<10}")

    print("\n--- Schema & sample row per file ---")
    for fname, result in report.items():
        if result["exists"]:
            print(f"\n{fname}")
            print(f"  columns: {result['columns']}")
            print(f"  sample : {result['sample']}")
        else:
            print(f"\n{fname}: FILE NOT FOUND")


if __name__ == "__main__":
    main()