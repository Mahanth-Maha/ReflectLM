import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.bfcl_ast import check_calls

CATS = ["simple", "multiple", "parallel", "parallel_multiple", "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple"]


def pick(acc):
    for v in acc:
        if v == "":
            continue
        if isinstance(v, dict):
            return {k: p for k, x in v.items() if (p := pick(x if isinstance(x, list) else [x])) is not None}
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            return [pick([x]) for x in v]
        return v
    return None


def gold_calls(gt):
    calls = []
    for entry in gt:
        name, params = next(iter(entry.items()))
        args = {k: pick(acc) for k, acc in params.items() if pick(acc) is not None}
        calls.append({"name": name, "arguments": args})
    return calls


def main(bfcl_dir=os.path.join(ROOT, "data/bench/bfcl")):
    total_bad = 0
    for c in CATS:
        rows = [json.loads(l) for l in open(os.path.join(bfcl_dir, f"BFCL_v3_{c}.json")) if l.strip()]
        gts = [json.loads(l)["ground_truth"] for l in open(os.path.join(bfcl_dir, "possible_answer", f"BFCL_v3_{c}.json")) if l.strip()]
        ans = {r["id"]: g for r, g in zip(rows, gts)}
        bad = Counter()
        examples = []
        for r in rows:
            ok, why = check_calls(gold_calls(ans[r["id"]]), ans[r["id"]], r["function"])
            if not ok:
                bad[why] += 1
                if len(examples) < 2:
                    examples.append((r["id"], why))
        total_bad += sum(bad.values())
        print(f"{c:<24} {len(rows) - sum(bad.values())}/{len(rows)} {dict(bad)} {examples}")
    return total_bad


if __name__ == "__main__":
    bad = main()
    print(f"gold failures: {bad} (BFCL data quirks: type/gold mismatches inside the dataset itself)")
    sys.exit(1 if bad > 40 else 0)
