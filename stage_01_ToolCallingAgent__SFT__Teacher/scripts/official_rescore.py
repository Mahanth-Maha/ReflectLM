import argparse
import glob
import json
import os

from bfcl_eval.constants.enums import Language
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

AST = ["simple", "multiple", "parallel", "parallel_multiple",
       "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple"]
NON_LIVE = AST[:4]
LIVE = AST[4:]
CHECKER_MODEL = "Qwen_Qwen3-1.7B"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def rescore(run_dir, bfcl_dir):
    per = {}
    for c in AST:
        gen_path = os.path.join(run_dir, "generations", f"BFCL_v3_{c}.jsonl")
        if not os.path.exists(gen_path):
            continue
        gens = read_jsonl(gen_path)
        qs = read_jsonl(os.path.join(bfcl_dir, f"BFCL_v3_{c}.json"))
        ans = read_jsonl(os.path.join(bfcl_dir, "possible_answer", f"BFCL_v3_{c}.json"))
        assert len(gens) == len(qs) == len(ans), c
        ok = 0
        for g, q, a in zip(gens, qs, ans):
            assert g["id"] == q["id"], (g["id"], q["id"])
            out = [{call["name"]: call["arguments"]} for call in g["calls"]]
            if not out:
                continue
            try:
                res = ast_checker(q["function"], out, a["ground_truth"], Language.PYTHON, c, CHECKER_MODEL)
            except Exception:
                continue
            ok += bool(res["valid"])
        per[c] = {"n": len(gens), "correct": ok, "accuracy": ok / len(gens)}
    summary = {}
    if all(c in per for c in NON_LIVE):
        summary["non_live_ast_macro"] = sum(per[c]["accuracy"] for c in NON_LIVE) / 4
    if all(c in per for c in LIVE):
        summary["live_ast_micro"] = sum(per[c]["correct"] for c in LIVE) / sum(per[c]["n"] for c in LIVE)
    return {"scorer": "bfcl_eval.eval_checker.ast_checker (official package), applied to calls parsed by utils/bfcl_ast.py",
            "summary": summary, "categories": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="benchmarks")
    ap.add_argument("--bfcl-dir", default="data/bench/bfcl")
    args = ap.parse_args()
    for report in sorted(glob.glob(os.path.join(args.root, "*", "benchmark_report.json"))):
        run_dir = os.path.dirname(report)
        if "summary" not in json.load(open(report)) or not os.path.isdir(os.path.join(run_dir, "generations")):
            continue
        res = rescore(run_dir, args.bfcl_dir)
        json.dump(res, open(os.path.join(run_dir, "official_ast.json"), "w"), indent=2)
        own = json.load(open(report))["summary"]
        parts = []
        for key in ("non_live_ast_macro", "live_ast_micro"):
            if own.get(key) is not None and key in res["summary"]:
                parts.append(f"{key} own {100 * own[key]:.1f} official {100 * res['summary'][key]:.1f}")
        print(f"{os.path.basename(run_dir):<28} " + " | ".join(parts))


if __name__ == "__main__":
    main()
