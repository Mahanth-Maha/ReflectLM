import argparse
import ast
import glob
import json
import os
import re
import sys
from datetime import datetime, timezone

from stage01_ToolCallingAgent__CPT.Phase_01_FineTune_07_BFCL_BenchMark_02_Run import generate_vllm, render_prompts

PY_TO_JSON = {"str": "string", "int": "integer", "float": "float", "bool": "boolean", "list": "array", "dict": "dict"}


def nexusraven(root):
    import pandas as pd

    q = pd.read_parquet(glob.glob(os.path.join(root, "standardized_queries", "*.parquet"))[0])
    a = pd.read_parquet(glob.glob(os.path.join(root, "standardized_api_list", "*.parquet"))[0])
    apis, defaults = {}, {}
    for r in a.itertuples():
        props, req, dflt = {}, [], {}
        for arg in r.args_dicts:
            node = {"description": str(arg.get("description", "")).lstrip(": ").strip()}
            t = PY_TO_JSON.get(str(arg.get("type")).split("[")[0].strip())
            if t:
                node["type"] = t
            props[arg["name"]] = node
            if arg.get("required"):
                req.append(arg["name"])
            dflt[arg["name"]] = arg.get("default")
        apis[(r.dataset, r.name)] = {"name": r.name, "description": " ".join(r.description.split())[:1500],
                                     "parameters": {"type": "dict", "properties": props, "required": req}}
        defaults[r.name] = dflt
    rows = []
    for i, r in enumerate(q.itertuples()):
        funcs = [apis[(r.dataset, n)] for n in r.context_functions if (r.dataset, n) in apis]
        rows.append({"id": f"nexusraven_{i}", "question": [[{"role": "user", "content": r.prompt}]], "function": funcs,
                     "gold": [{"name": r.python_function_name, "arguments": json.loads(r.python_args_dict)}], "subset": r.dataset})
    return rows, defaults


def parse_api_request_loose(expr):
    m = re.match(r"^\[?\s*(\w+)\((.*)\)\s*\]?$", expr, re.DOTALL)
    args = {}
    for part in re.split(r",\s*(?=\w+=)", m.group(2)) if m.group(2).strip() else []:
        k, v = part.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        args[k.strip()] = v
    return [{"name": m.group(1), "arguments": args}]


def parse_api_request(text):
    expr = text.split("API-Request:", 1)[1].strip()
    try:
        tree = ast.parse(expr, mode="eval").body
    except SyntaxError:
        return parse_api_request_loose(expr)
    calls = tree.elts if isinstance(tree, ast.List) else [tree]
    out = []
    for c in calls:
        out.append({"name": c.func.id, "arguments": {k.arg: ast.literal_eval(k.value) for k in c.keywords}})
    return out


def apibank_l1(root):
    data = json.load(open(os.path.join(root, "test-data", "level-1-api.json")))
    rows = []
    for i, d in enumerate(data):
        funcs = []
        for line in d["instruction"].split("API descriptions:", 1)[1].strip().splitlines():
            line = line.strip()
            if not line:
                continue
            spec = json.loads(line)
            props = {}
            for k, v in spec.get("input_parameters", {}).items():
                node = {"description": v.get("description", "")}
                t = PY_TO_JSON.get(str(v.get("type")).split("(")[0].strip())
                if t:
                    node["type"] = t
                props[k] = node
            funcs.append({"name": spec["name"], "description": spec.get("description", ""),
                          "parameters": {"type": "dict", "properties": props, "required": list(props)}})
        turns = []
        for line in d["input"].replace("Generate API Request:", "").strip().splitlines():
            m = re.match(r"^(User|AI):\s?(.*)$", line)
            if m:
                turns.append({"role": "user" if m.group(1) == "User" else "assistant", "content": m.group(2)})
            elif turns:
                turns[-1]["content"] += "\n" + line
        while turns and turns[-1]["role"] != "user":
            turns.pop()
        rows.append({"id": f"apibank_l1_{i}", "question": [[{"role": "system", "content": "The current year is 2023."}] + turns], "function": funcs,
                     "gold": parse_api_request(d["expected_output"]), "subset": d["file"].split("-level")[0]})
    return rows, {}


def api_request_calls(text):
    m = re.search(r"API-Request:\s*(\[.*?\)\])", text or "", re.DOTALL)
    if not m:
        return []
    try:
        return parse_api_request("API-Request: " + m.group(1))
    except Exception:
        return []


def nval(v):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip()
        try:
            return float(s)
        except ValueError:
            return re.sub(r"[\s'\".,]", "", s).lower()
    if isinstance(v, (list, tuple)):
        return [nval(x) for x in v]
    if isinstance(v, dict):
        return {k: nval(x) for k, x in v.items()}
    return v


def is_default(v, d):
    return v is None or v == "" or str(v) == str(d) or (str(d) == "None" and v in (None, "None", ""))


def match(pred, gold, defaults):
    from utils.bfcl_ast import norm_name

    if len(pred) != len(gold):
        return False, "wrong_count" if pred else "no_call"
    p, g = pred[0], gold[0]
    if norm_name(p["name"]) != norm_name(g["name"]):
        return False, "wrong_function"
    pa, ga, dflt = p["arguments"], g["arguments"], defaults.get(g["name"], {})
    for k, v in ga.items():
        if k not in pa:
            return False, "missing_arg"
        if nval(pa[k]) != nval(v):
            return False, "wrong_value"
    for k, v in pa.items():
        if k not in ga and not is_default(v, dflt.get(k)):
            return False, "extra_arg"
    return True, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prompt-style", choices=["reflect", "native", "nothink"], default="native")
    ap.add_argument("--suites", nargs="+", default=["nexusraven", "apibank_l1"])
    ap.add_argument("--out-root", default="benchmarks")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--rescore-only", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from utils.bfcl_ast import parse_tool_calls

    loaders = {"nexusraven": lambda: nexusraven("data/bench/nexusraven"), "apibank_l1": lambda: apibank_l1("data/bench/apibank")}
    loaded = {s: loaders[s]() for s in args.suites}
    if args.limit:
        loaded = {s: (rows[: args.limit], d) for s, (rows, d) in loaded.items()}
    out_dir = os.path.join(args.out_root, args.tag)
    spans = {}
    if args.rescore_only:
        results, wall = [], json.load(open(os.path.join(out_dir, "extra_report.json")))["wall_s"]
        for s, (rows, _) in loaded.items():
            start = len(results)
            gens = [json.loads(l)["output"] for l in open(os.path.join(out_dir, "generations", f"{s}.jsonl"))]
            assert len(gens) == len(rows), (s, len(gens), len(rows))
            results.extend((g, 0, None) if g is not None else None for g in gens)
            spans[s] = (start, len(results))
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
        flat = []
        for s, (rows, _) in loaded.items():
            start = len(flat)
            flat.extend(render_prompts(tok, rows, args.prompt_style, {}))
            spans[s] = (start, len(flat))
        results, wall = generate_vllm(args.model, flat, args)

    os.makedirs(os.path.join(out_dir, "generations"), exist_ok=True)
    suites = {}
    for s, (rows, defaults) in loaded.items():
        a, b = spans[s]
        correct, name_ok, reasons, per_subset = 0, 0, {}, {}
        with open(os.path.join(out_dir, "generations", f"{s}.jsonl"), "w") as f:
            for row, res in zip(rows, results[a:b]):
                text = res[0] if res else None
                calls = parse_tool_calls(text, loose=args.prompt_style == "native")[0] if text else []
                if not calls and s == "apibank_l1":
                    calls = api_request_calls(text)
                ok, why = match(calls, row["gold"], defaults) if res else (False, "prompt_too_long")
                correct += ok
                name_ok += bool(calls) and calls[0]["name"] == row["gold"][0]["name"]
                reasons[why] = reasons.get(why, 0) + 1
                sub = per_subset.setdefault(row["subset"], [0, 0])
                sub[0] += ok
                sub[1] += 1
                f.write(json.dumps({"id": row["id"], "correct": ok, "reason": why, "gold": row["gold"], "calls": calls, "output": text}, ensure_ascii=False) + "\n")
        n = len(rows)
        suites[s] = {"n": n, "accuracy": correct / n, "function_name_accuracy": name_ok / n,
                     "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
                     "per_subset": {k: v[0] / v[1] for k, v in sorted(per_subset.items())}}
        print(f"{s:<12} acc {100 * correct / n:5.1f}  name {100 * name_ok / n:5.1f}  n={n}  {suites[s]['reasons']}", flush=True)
    report = {"tag": args.tag, "model": args.model, "prompt_style": args.prompt_style,
              "scorer": "exact call match (name + normalized argument values; extra args allowed only at their default). "
                        "NexusRaven: standardized_queries. API-Bank: level-1 test set, AST approximation of the execution metric; "
                        "API-Bank also accepts the dataset's own `API-Request: [Func(k=v)]` format when no <tool_call> is present.",
              "sampling": {"temperature": 0.0, "max_tokens": args.max_tokens, "seed": args.seed},
              "limit": args.limit, "suites": suites, "wall_s": wall,
              "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    json.dump(report, open(os.path.join(out_dir, "extra_report.json"), "w"), indent=2)


if __name__ == "__main__":
    sys.exit(main())
