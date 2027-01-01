import json
import requests


def render_prompt(tokenizer, messages, tools=None, enable_thinking=False):
    kwargs = {"add_generation_prompt": True, "tokenize": False}
    if tools:
        kwargs["tools"] = tools
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=enable_thinking, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def generate_batch_vllm(
    model_name,
    prompts,
    temperature=0.0,
    top_p=1.0,
    max_tokens=512,
    seed=0,
    max_model_len=16384,
    max_num_seqs=32,
    gpu_memory_utilization=0.90,
    language_model_only=True,
    enforce_eager=False,
    dtype="bfloat16",
):
    from vllm import LLM, SamplingParams

    llm_kwargs = {
        "model": model_name,
        "dtype": dtype,
        "max_model_len": max_model_len,
        "max_num_seqs": max_num_seqs,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enforce_eager": enforce_eager,
        "trust_remote_code": True,
    }
    if language_model_only:
        llm_kwargs["language_model_only"] = True

    try:
        llm = LLM(**llm_kwargs)
    except TypeError:
        llm_kwargs.pop("language_model_only", None)
        llm = LLM(**llm_kwargs)

    params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
    )
    outputs = llm.generate(prompts, params)
    results = []
    for o in outputs:
        cand = o.outputs[0]
        results.append({
            "text": cand.text,
            "token_ids": list(cand.token_ids),
            "finish_reason": cand.finish_reason,
        })
    return results


def chat_openai(
    base_url,
    model_name,
    messages,
    tools=None,
    temperature=0.0,
    max_tokens=512,
    api_key="EMPTY",
    timeout=120,
):
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    r = requests.post(url, headers=headers, data=json.dumps(payload), timeout=timeout)
    r.raise_for_status()
    data = r.json()
    msg = data["choices"][0]["message"]
    return {
        "content": msg.get("content") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "usage": data.get("usage") or {},
    }


def token_ids_and_mask(prompt_token_ids, turns):
    ids = list(prompt_token_ids)
    mask = [0] * len(prompt_token_ids)
    for t in turns:
        role = t["role"]
        t_ids = list(t["token_ids"])
        ids.extend(t_ids)
        val = 1 if role == "assistant" else 0
        mask.extend([val] * len(t_ids))
    return ids, mask
