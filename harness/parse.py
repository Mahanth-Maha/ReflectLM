import json
import re

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
TOOL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
FUNC_RE = re.compile(r"<function=([^\s>]+)>(.*?)</function>", re.DOTALL)
PARAM_RE = re.compile(r"<parameter=([^\s>]+)>(.*?)</parameter>", re.DOTALL)


def strip_think(text):
    return THINK_RE.sub("", text or "").strip()


def coerce_value(raw, prop_schema):
    if not isinstance(raw, str):
        return raw, None
    val = raw.strip()
    expected = (prop_schema or {}).get("type")
    if isinstance(expected, list):
        for t in expected:
            if t == "null" and val.lower() in ("null", "none", ""):
                return None, None
            res, err = coerce_value(val, {"type": t})
            if err is None:
                return res, None
        return raw, "type_error"
    if expected == "string" or expected is None:
        return raw.strip("\n"), None
    if expected == "null":
        if val.lower() in ("null", "none", ""):
            return None, None
        return raw, "type_error"
    if expected == "boolean":
        low = val.lower()
        if low in ("true", "1"):
            return True, None
        if low in ("false", "0"):
            return False, None
        return raw, "type_error"
    if expected == "integer":
        try:
            if "." in val:
                fval = float(val)
                if fval.is_integer():
                    return int(fval), None
                return raw, "type_error"
            return int(val), None
        except ValueError:
            return raw, "type_error"
    if expected == "number":
        try:
            return float(val), None
        except ValueError:
            return raw, "type_error"
    if expected in ("array", "object"):
        try:
            parsed = json.loads(val)
        except json.JSONDecodeError:
            return raw, "json_value_error"
        if expected == "array" and not isinstance(parsed, list):
            return raw, "type_error"
        if expected == "object" and not isinstance(parsed, dict):
            return raw, "type_error"
        return parsed, None
    return raw, None


def schema_by_name(schemas):
    out = {}
    for s in schemas or []:
        if "function" in s:
            fn = s["function"]
            out[fn["name"]] = fn
        elif "name" in s:
            out[s["name"]] = s
    return out


def coerce_args(raw_args, fn_schema):
    params = (fn_schema or {}).get("parameters") or {}
    props = params.get("properties") or {}
    coerced = {}
    errors = []
    for k, v in raw_args.items():
        if k not in props:
            coerced[k] = v
            errors.append(("unknown_parameter", k))
            continue
        val, err = coerce_value(v, props[k])
        coerced[k] = val
        if err:
            errors.append((err, k))
    return coerced, errors


def parse_json_fallback(text):
    clean = strip_think(text)
    blocks = TOOL_BLOCK_RE.findall(clean)
    calls = []
    broken = False
    for b in blocks:
        body = b.strip()
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            broken = True
            continue
        if isinstance(obj, dict) and "name" in obj:
            args = obj.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    broken = True
                    continue
            if isinstance(args, dict):
                calls.append({"name": obj["name"], "arguments": args, "format_drift": True})
            else:
                broken = True
        else:
            broken = True
    return calls, broken


def parse_tool_calls(text, schemas=None):
    clean = strip_think(text)
    blocks = TOOL_BLOCK_RE.findall(clean)
    if not blocks:
        if "<tool_call>" in clean or "<function=" in clean:
            return {"calls": [], "errors": ["broken_xml"], "format_drift": False, "text": clean}
        return {"calls": [], "errors": [], "format_drift": False, "text": clean}

    smap = schema_by_name(schemas)
    calls = []
    errors = []
    format_drift = False

    for b in blocks:
        funcs = FUNC_RE.findall(b)
        if not funcs:
            fb_calls, fb_broken = parse_json_fallback(f"<tool_call>{b}</tool_call>")
            if fb_calls and not fb_broken:
                format_drift = True
                for fc in fb_calls:
                    name = fc["name"]
                    if smap and name not in smap:
                        errors.append("unknown_function")
                    if smap and name in smap:
                        args, errs = coerce_args(fc["arguments"], smap[name])
                        fc["arguments"] = args
                        for e, _ in errs:
                            errors.append(e)
                        req = (smap[name].get("parameters") or {}).get("required") or []
                        for r in req:
                            if r not in fc["arguments"]:
                                errors.append("missing_required")
                    calls.append(fc)
            else:
                errors.append("broken_xml")
            continue

        for fname, body in funcs:
            raw_args = {}
            for pname, pval in PARAM_RE.findall(body):
                raw_args[pname.strip()] = pval.strip("\n")
            if "<parameter=" in PARAM_RE.sub("", body):
                errors.append("broken_xml")
            if smap and fname not in smap:
                errors.append("unknown_function")
                calls.append({"name": fname, "arguments": raw_args, "format_drift": False})
                continue
            if smap:
                args, errs = coerce_args(raw_args, smap[fname])
                for e, _ in errs:
                    errors.append(e)
                req = (smap[fname].get("parameters") or {}).get("required") or []
                for r in req:
                    if r not in args:
                        errors.append("missing_required")
            else:
                args = raw_args
            calls.append({"name": fname, "arguments": args, "format_drift": False})

    outside_text = TOOL_BLOCK_RE.sub("", clean).strip()
    return {
        "calls": calls,
        "errors": errors,
        "format_drift": format_drift,
        "text": outside_text,
    }


def parse_with_adapter(text, schemas=None, adapter="qwen3_xml"):
    if adapter == "qwen3_xml":
        return parse_tool_calls(text, schemas)
    if adapter == "hermes_json":
        clean = strip_think(text)
        calls, broken = parse_json_fallback(clean)
        smap = schema_by_name(schemas)
        errors = ["broken_xml"] if broken else []
        for c in calls:
            c["format_drift"] = False
            name = c["name"]
            if smap and name not in smap:
                errors.append("unknown_function")
            elif smap:
                args, errs = coerce_args(c["arguments"], smap[name])
                c["arguments"] = args
                for e, _ in errs:
                    errors.append(e)
                req = (smap[name].get("parameters") or {}).get("required") or []
                for r in req:
                    if r not in args:
                        errors.append("missing_required")
        outside = TOOL_BLOCK_RE.sub("", clean).strip()
        return {"calls": calls, "errors": errors, "format_drift": False, "text": outside}
    raise ValueError(f"unknown adapter: {adapter}")


def classify_error(text, parsed=None, schemas=None):
    if parsed is None:
        parsed = parse_tool_calls(text, schemas)
    if parsed["errors"]:
        return parsed["errors"][0]
    if not parsed["calls"]:
        return "no_call"
    return "ok"


class StreamToolParser:
    def __init__(self, schemas=None):
        self.schemas = schemas
        self.buf = ""
        self.emitted = 0

    def feed(self, delta):
        self.buf += delta
        parsed = parse_tool_calls(self.buf, self.schemas)
        new_calls = parsed["calls"][self.emitted:]
        self.emitted = len(parsed["calls"])
        return new_calls

    def finish(self):
        return parse_tool_calls(self.buf, self.schemas)
