#!/usr/bin/env python
import argparse
import asyncio
import hashlib
import json
import logging
import os
import random
import re
import time
import httpx

from openai import AsyncOpenAI

logger = logging.getLogger("generate_synthetic")

GENERATION_PROMPT = """You are generating ONE training example for a tool-calling AI assistant.

Tool catalog (pick exactly ONE relevant tool, or set "tool_needed": false if none apply):
{tools_json}

Task: Invent a realistic user query that requires (or does not require) one of these tools.
Then write:
  1. A short first-person reasoning trace (2-4 sentences) explaining your plan.
  2. Either a tool_call (name + arguments matching the schema exactly) or, if no tool fits,
     a direct final answer instead.

Output STRICT JSON with this schema, nothing else:
{{
  "query": "...",
  "think": "...",
  "tool_needed": true/false,
  "tool_call": {{"name": "...", "arguments": {{...}}}} or null,
  "direct_answer": "..." or null
}}"""

QUALITY_CHECK_PROMPT = """Rate this training example from 1-5 on:
- Realism (is the query something a real user would ask?)
- Correctness (does the tool_call/answer logically follow from the query?)
- Formatting (is arguments valid and complete for the tool schema?)

Example:
{example}

Respond with ONLY a single integer 1-5 (overall quality score)."""


def setup_logging(verbose: bool):
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def hash_query(query: str) -> str:
    return hashlib.md5(query.strip().lower().encode()).hexdigest()


# async def generate_one(client, model, tools_catalog, sem):
#     tool_subset = random.sample(tools_catalog, k=min(3, len(tools_catalog)))
#     async with sem:
#         try:
#             resp = await client.chat.completions.create(
#                 model=model,
#                 messages=[{"role": "user", "content": GENERATION_PROMPT.format(
#                     tools_json=json.dumps(tool_subset))}],
#                 max_tokens=400, temperature=0.9,
#                 response_format={"type": "json_object"},
#             )
#             return json.loads(resp.choices[0].message.content)
#         except Exception as e:
#             logger.debug(f"generate_one failed: {e}")
#             return None

async def generate_one(client, model, tools_catalog, sem):
    tool_subset = random.sample(tools_catalog, k=min(random.randint(2,8), len(tools_catalog)))
    async with sem:
        try:
            # Added asyncio.wait_for with a 60-second timeout
            resp = await asyncio.wait_for(
                client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": GENERATION_PROMPT.format(
                        tools_json=json.dumps(tool_subset))}],
                    max_tokens=750, temperature=0.85,
                    response_format={"type": "json_object"},
                ),
                timeout=90.0 
            )
            return json.loads(resp.choices[0].message.content)
        except asyncio.TimeoutError:
            logger.debug("generate_one timed out.")
            return None
        except Exception as e:
            logger.debug(f"generate_one failed: {e}")
            return None


# async def quality_score(client, model, example, sem):
#     async with sem:
#         try:
#             resp = await client.chat.completions.create(
#                 model=model,
#                 messages=[{"role": "user", "content": QUALITY_CHECK_PROMPT.format(
#                     example=json.dumps(example))}],
#                 max_tokens=5, temperature=0.0,
#             )
#             score_text = resp.choices[0].message.content.strip()
#             match = re.search(r"[1-5]", score_text)
#             return int(match.group()) if match else 0
#         except Exception as e:
#             logger.debug(f"quality_score failed: {e}")
#             return 0

async def quality_score(client, model, example, sem):
    async with sem:
        try:
            # Added asyncio.wait_for with a 15-second timeout (since max_tokens=5)
            resp = await asyncio.wait_for(
                client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": QUALITY_CHECK_PROMPT.format(
                        example=json.dumps(example))}],
                    max_tokens=5, temperature=0.0,
                ),
                timeout=15.0
            )
            score_text = resp.choices[0].message.content.strip()
            match = re.search(r"[1-5]", score_text)
            return int(match.group()) if match else 0
        except asyncio.TimeoutError:
            logger.debug("quality_score timed out.")
            return 0
        except Exception as e:
            logger.debug(f"quality_score failed: {e}")
            return 0


def make_client_pool(ports):
    # Set a strict 60-second timeout for all network operations
    return [
        AsyncOpenAI(
            base_url=f"http://localhost:{p}/v1", 
            api_key="none",
            timeout=httpx.Timeout(60.0)
        ) 
        for p in ports
    ]

def checkpoint_save(accepted, out_path):
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w") as f:
        for row in accepted:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp_path, out_path)  # atomic swap, safe if killed mid-write


async def main_async(args):
    with open(args.tools_catalog) as f:
        tools_catalog = json.load(f)

    clients = make_client_pool(args.ports)
    gen_sem = asyncio.Semaphore(args.concurrency)
    judge_sem = asyncio.Semaphore(args.concurrency)

    seen_hashes = set()
    accepted = []
    round_num = 0
    start_time = time.time()

    while len(accepted) < args.n_target and round_num < args.max_rounds:
        round_num += 1
        batch_size = min(args.batch_size, (args.n_target - len(accepted)) * 2)
        logger.info(f"[Round {round_num}] Generating {batch_size} candidates "
                    f"({len(accepted)}/{args.n_target} accepted so far)...")

        gen_tasks = [
            generate_one(clients[i % len(clients)], args.teacher_model, tools_catalog, gen_sem)
            for i in range(batch_size)
        ]
        candidates = await asyncio.gather(*gen_tasks)
        candidates = [c for c in candidates if c is not None]

        deduped = []
        for c in candidates:
            q = c.get("query", "")
            h = hash_query(q)
            if h in seen_hashes or not q or len(q) < 8:
                continue
            seen_hashes.add(h)
            deduped.append(c)

        judge_tasks = [
            quality_score(clients[i % len(clients)], args.teacher_model, c, judge_sem)
            for i, c in enumerate(deduped)
        ]
        scores = await asyncio.gather(*judge_tasks)

        for c, s in zip(deduped, scores):
            if s >= args.min_quality_score:
                c["_quality_score"] = s
                accepted.append(c)

        elapsed = time.time() - start_time
        rate = len(accepted) / elapsed * 3600 if elapsed > 0 else 0
        logger.info(f"  -> {len(deduped)} unique, "
                    f"{sum(1 for s in scores if s >= args.min_quality_score)} passed. "
                    f"Total accepted: {len(accepted)}/{args.n_target} "
                    f"(~{rate:.0f} rows/hr)")

        checkpoint_save(accepted, args.out)  # crash-safe: always resumable up to last round

    accepted = accepted[: args.n_target]
    checkpoint_save(accepted, args.out)
    logger.info(f"DONE. Final synthetic dataset: {len(accepted)} rows -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", type=int, nargs="+", required=True)
    ap.add_argument("--teacher_model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--tools_catalog", default="tools/tools_catalog.json")
    ap.add_argument("--n_target", type=int, default=20000)
    ap.add_argument("--batch_size", type=int, default=500)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--min_quality_score", type=int, default=4)
    ap.add_argument("--max_rounds", type=int, default=50)
    ap.add_argument("--out", default="data/raw/synthetic_apigen_style.jsonl")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    setup_logging(args.verbose)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

"""

python Phase_01_FineTune_04_Generate_Synthetic_Dataset.py \
    --ports 8010 8011 8012 8013 \
    --teacher_model Qwen/Qwen2.5-14B-Instruct \
    --tools_catalog tools/tools_catalog.json \
    --n_target 20000 --batch_size 500 --concurrency 32 \
    --min_quality_score 4 \
    --out data/raw/synthetic_apigen_style.jsonl
    
### SINGLE GPU USED CMD:

nohup python Phase_01_FineTune_04_Generate_Synthetic_Dataset.py \
  --ports 8010 \
  --teacher_model Qwen/Qwen2.5-14B-Instruct \
  --tools_catalog tools/tools_catalog.json \
  --n_target 100000 --batch_size 250 --concurrency 16 \
  --min_quality_score 4 \
  --out data/raw/synthetic_apigen_style.jsonl \
  > logs/gen/synthetic_data_gen.log 2>&1 &

"""