#!/usr/bin/env python
import argparse
import asyncio
import json
import logging
import os
import re

from openai import AsyncOpenAI

logger = logging.getLogger("generate_thoughts_apigen")

THOUGHT_PROMPT = """Given this user query and the tool call(s) that correctly answer it,
write a short (2-4 sentence) internal reasoning trace explaining WHY these tools and
arguments were chosen. Write in first person, as if reasoning before acting.
Do not restate the tool call JSON. Do not add extra commentary. Output ONLY the reasoning text.

Available tools (from system prompt): {tools_desc}
User query: {query}
Tool call(s) made: {tool_calls}

Reasoning:"""


def setup_logging(verbose: bool):
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def extract_tools_desc(system_content: str) -> str:
    match = re.search(r"<tools>(.*?)</tools>", system_content, re.DOTALL)
    return match.group(1) if match else "[]"


def make_client_pool(ports):
    return [AsyncOpenAI(base_url=f"http://localhost:{p}/v1", api_key="none") for p in ports]


async def gen_think(client, model, row, sem):
    messages = row["messages"]
    system_msg = next((m["content"] for m in messages if m["role"] == "system"), "")
    user_msg = next((m["content"] for m in messages if m["role"] == "user"), "")
    assistant_msg = next((m["content"] for m in messages if m["role"] == "assistant"), "")

    tools_desc = extract_tools_desc(system_msg)

    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": THOUGHT_PROMPT.format(
                    tools_desc=tools_desc, query=user_msg, tool_calls=assistant_msg)}],
                max_tokens=120, temperature=0.3,
            )
            think = resp.choices[0].message.content.strip()
            think = re.sub(r"^Reasoning:\s*", "", think)
        except Exception as e:
            logger.debug(f"gen_think failed: {e}")
            think = ""

    row["_think"] = think
    return row


def inject_think(row):
    """Prepend <think>...</think> to the assistant message content."""
    think = row.pop("_think", "")
    if not think:
        return row
    for m in row["messages"]:
        if m["role"] == "assistant":
            m["content"] = f"<think>{think}</think>\n{m['content']}"
            break
    return row


async def main_async(args):
    clients = make_client_pool(args.ports)
    sem = asyncio.Semaphore(args.concurrency)

    rows = []
    with open(args.in_path) as f:
        for line in f:
            rows.append(json.loads(line))
    if args.limit:
        rows = rows[: args.limit]

    logger.info(f"Generating <think> traces for {len(rows)} APIGen rows using {args.teacher_model} ...")

    tasks = [gen_think(clients[i % len(clients)], args.teacher_model, r, sem) for i, r in enumerate(rows)]
    results = []
    for i, coro in enumerate(asyncio.as_completed(tasks)):
        results.append(await coro)
        if (i + 1) % args.batch_size == 0:
            logger.info(f"  {i+1}/{len(rows)} done")
            tmp_out = [inject_think(dict(r)) for r in results]
            with open(args.out_path, "w") as f:
                for r in tmp_out:
                    f.write(json.dumps(r) + "\n")

    final_rows = [inject_think(r) for r in results]
    with open(args.out_path, "w") as f:
        for r in final_rows:
            f.write(json.dumps(r) + "\n")
    logger.info(f"DONE. Saved {len(final_rows)} rows -> {args.out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_path", required=True)
    ap.add_argument("--out_path", required=True)
    ap.add_argument("--ports", type=int, nargs="+", required=True)
    ap.add_argument("--teacher_model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=500)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    setup_logging(args.verbose)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()