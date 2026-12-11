import json
import re

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)
STD_RE = re.compile(r"[ ,./\-_*^]")

PY_TYPES = {
    "string": str,
    "integer": int,
    "float": float,
    "number": float,
    "boolean": bool,
    "array": list,
    "tuple": list,
    "dict": dict,
    "object": dict,
}


def norm_name(name):
    return str(name).replace(".", "_")


def strip_think(text):
    return THINK_RE.sub("", text or "")


def loose_blocks(body):
    body = body.replace("<|python_tag|>", "").strip()
    if body.startswith("```"):
        body = re.sub(r"^```(?:json)?|```$", "", body.strip()).strip()
    if not body or body[0] not in "[{":
        return []
    try:
        json.loads(body)
        return [body]
    except json.JSONDecodeError:
        pass
    lines = [ln.strip().rstrip(";") for ln in body.splitlines() if ln.strip()]
    return lines if all(ln[:1] in "[{" for ln in lines) else [body]


def parse_tool_calls(text, loose=False):
    body = strip_think(text)
    blocks = TOOL_CALL_RE.findall(body)
    if not blocks and loose:
        blocks = loose_blocks(body)
    calls, bad = [], 0
    for b in blocks:
        b = b.strip()
        if not b:
            continue
        try:
            obj = json.loads(b)
        except json.JSONDecodeError:
            bad += 1
            continue
        objs = obj if isinstance(obj, list) else [obj]
        for o in objs:
            if not isinstance(o, dict):
                bad += 1
                continue
            name = o.get("name", o.get("tool_name"))
            args = o.get("arguments", o.get("parameters", o.get("tool_arguments", {})))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    bad += 1
                    continue
            if name is None or not isinstance(args, dict):
                bad += 1
                continue
            calls.append({"name": name, "arguments": args})
    return calls, len(blocks), bad


def std_str(s):
    return STD_RE.sub("", s).lower().replace("'", '"')


def std_value(v):
    if isinstance(v, str):
        return std_str(v)
    if isinstance(v, list):
        return [std_value(x) for x in v]
    if isinstance(v, dict):
        return {k: std_value(x) for k, x in v.items()}
    return v


def type_ok(value, spec):
    t = (spec or {}).get("type", "any")
    if t == "any" or t not in PY_TYPES:
        return True, value
    want = PY_TYPES[t]
    if want is float and isinstance(value, int) and not isinstance(value, bool):
        return True, float(value)
    if want is int and isinstance(value, bool):
        return False, value
    if want is float and isinstance(value, bool):
        return False, value
    if want is list and isinstance(value, tuple):
        value = list(value)
    if not isinstance(value, want):
        return False, value
    if want is list and "items" in spec:
        out = []
        for x in value:
            ok, x = type_ok(x, spec["items"])
            if not ok:
                return False, value
            out.append(x)
        value = out
    return True, value


def dict_match(value, candidate):
    if candidate == "":
        return False
    if not isinstance(candidate, dict):
        return std_value(value) == std_value(candidate)
    for k in value:
        if k not in candidate:
            return False
    for k, acc in candidate.items():
        acc = acc if isinstance(acc, list) else [acc]
        if k not in value:
            if "" not in acc:
                return False
            continue
        if not value_match(value[k], acc):
            return False
    return True


def value_match(value, acceptable):
    if isinstance(value, dict):
        return any(dict_match(value, c) for c in acceptable if c != "")
    if isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
        for cand in acceptable:
            if isinstance(cand, list) and len(cand) == len(value):
                if all(dict_match(v, c) for v, c in zip(value, cand)):
                    return True
        return False
    sv = std_value(value)
    for c in acceptable:
        if c == "" and value != "":
            continue
        if std_value(c) == sv:
            return True
    return False


def check_call(call, gt_name, gt_params, func_desc):
    if norm_name(call["name"]) != norm_name(gt_name):
        return False, "wrong_function"
    params = (func_desc or {}).get("parameters", {}) or {}
    props = params.get("properties", {}) or {}
    required = params.get("required", []) or []
    args = call["arguments"]
    for r in required:
        if r not in args:
            return False, "missing_required"
    for k, v in args.items():
        if k not in gt_params:
            return False, "unexpected_param"
        ok, v = type_ok(v, props.get(k))
        if not ok:
            return False, "type_error"
        if not value_match(v, gt_params[k]):
            return False, "wrong_value"
    for k, acc in gt_params.items():
        if k not in args and "" not in acc:
            return False, "missing_optional"
    return True, "ok"


def check_calls(calls, ground_truth, functions):
    desc = {norm_name(f["name"]): f for f in functions}
    if not calls:
        return False, "no_call"
    if len(calls) != len(ground_truth):
        return False, "wrong_count"
    gts = [next(iter(g.items())) for g in ground_truth]
    used = [False] * len(calls)
    last = ["ok"]

    def assign(i):
        if i == len(gts):
            return True
        name, params = gts[i]
        for j, c in enumerate(calls):
            if used[j]:
                continue
            ok, why = check_call(c, name, params, desc.get(norm_name(name)))
            if ok:
                used[j] = True
                if assign(i + 1):
                    return True
                used[j] = False
            else:
                last[0] = why
        return False

    if assign(0):
        return True, "ok"
    return False, last[0]
