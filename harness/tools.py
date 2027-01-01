from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import json
import jsonschema


def estimate_tokens(text):
    return max(1, int(len((text or "").split()) * 1.35))


def truncate_text(text, max_tokens=2000):
    if not text:
        return text
    if estimate_tokens(text) <= max_tokens:
        return text
    words = text.split()
    keep = max(1, int(max_tokens / 1.35))
    return " ".join(words[:keep]) + "\n[truncated]"


class ToolRegistry:
    def __init__(self, version="v1"):
        self.version = version
        self._tools = {}

    def register(self, name, fn, description, parameters):
        schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        }
        self._tools[name] = {"fn": fn, "schema": schema}

    def names(self):
        return list(self._tools.keys())

    def schemas(self, subset=None, distractors=None):
        keys = list(subset) if subset is not None else list(self._tools.keys())
        out = [self._tools[k]["schema"] for k in keys if k in self._tools]
        if distractors:
            out.extend(distractors)
        return out

    def validate(self, call):
        name = call.get("name")
        if name not in self._tools:
            return False, f"unknown tool: {name}. available: {', '.join(self._tools.keys())}"
        args = call.get("arguments")
        if not isinstance(args, dict):
            return False, "arguments must be an object"
        param_schema = self._tools[name]["schema"]["function"]["parameters"]
        try:
            jsonschema.validate(instance=args, schema=param_schema)
        except jsonschema.ValidationError as e:
            return False, f"invalid arguments for {name}: {e.message}"
        return True, None

    def _run_one(self, call, ctx, max_tokens):
        name = call.get("name")
        ok, err = self.validate(call)
        if not ok:
            return {"name": name, "ok": False, "error": err, "content": json.dumps({"error": err})}
        fn = self._tools[name]["fn"]
        try:
            result = fn(**call["arguments"]) if ctx is None else fn(ctx=ctx, **call["arguments"])
        except TypeError:
            try:
                result = fn(**call["arguments"])
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                return {"name": name, "ok": False, "error": msg, "content": json.dumps({"error": msg})}
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            return {"name": name, "ok": False, "error": msg, "content": json.dumps({"error": msg})}

        if isinstance(result, (dict, list)):
            text = json.dumps(result, ensure_ascii=False)
        else:
            text = str(result)
        text = truncate_text(text, max_tokens=max_tokens)
        return {"name": name, "ok": True, "error": None, "content": text}

    def execute(self, calls, ctx=None, timeout_s=15.0, max_tokens=2000):
        if not calls:
            return []
        if len(calls) == 1:
            return [self._run_one(calls[0], ctx, max_tokens)]
        results = [None] * len(calls)
        with ThreadPoolExecutor(max_workers=min(8, len(calls))) as pool:
            futs = [(i, pool.submit(self._run_one, c, ctx, max_tokens)) for i, c in enumerate(calls)]
            for i, fut in futs:
                try:
                    results[i] = fut.result(timeout=timeout_s)
                except FutureTimeout:
                    err = f"tool {calls[i].get('name')} timed out after {timeout_s}s"
                    results[i] = {
                        "name": calls[i].get("name"),
                        "ok": False,
                        "error": err,
                        "content": json.dumps({"error": err}),
                    }
        return results
