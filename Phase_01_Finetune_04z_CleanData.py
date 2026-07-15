# %%
import json
import os
import re
import hashlib
from collections import Counter
import config

# %%
RAW_DIR = f"{config.DATA_DIR}/raw"
CLEAN_DIR = f"{config.DATA_DIR}/clean"
os.makedirs(CLEAN_DIR, exist_ok=True)

# %%
def load_jsonl(path):
    rows = []
    if not os.path.exists(path):
        print(f"  [!] Missing: {path}")
        return rows
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows

def write_jsonl(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def hash_text(text: str) -> str:
    return hashlib.md5(text.strip().lower().encode()).hexdigest()

manifest = {"categories": {}}
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

# %%
def dedupe_think_blocks(content: str) -> str:
    blocks = THINK_BLOCK_RE.findall(content)
    if not blocks:
        return content
    unique_blocks = list(dict.fromkeys(b.strip() for b in blocks))
    remainder = THINK_BLOCK_RE.sub("", content).strip()
    rebuilt = "\n".join(f"<think>{b}</think>" for b in unique_blocks)
    return f"{rebuilt}\n{remainder}".strip() if remainder else rebuilt

# %%
import tqdm
import datetime

# %%
def clean_apigen(raw_path):
    a = datetime.datetime.now()
    print(f"Loading APIGen...")
    b = datetime.datetime.now()
    rows = load_jsonl(raw_path)
    print(f"Loaded {len(rows)} raw APIGen rows from {raw_path} [Time: {b-a}]")

    cleaned = []
    seen_hashes = set()
    stats = Counter()

    for row in tqdm.tqdm(rows):
        messages = row.get("messages")
        if not messages or len(messages) < 3:
            stats["dropped_malformed"] += 1
            continue

        system_msg = next((m for m in messages if m["role"] == "system"), None)
        user_msg = next((m for m in messages if m["role"] == "user"), None)
        assistant_msg = next((m for m in messages if m["role"] == "assistant"), None)

        if not (system_msg and user_msg and assistant_msg):
            stats["dropped_missing_role"] += 1
            continue

        user_content = user_msg["content"].strip()
        assistant_content = assistant_msg["content"].strip()

        if not user_content or not assistant_content:
            stats["dropped_blank"] += 1
            continue

        assistant_content = dedupe_think_blocks(assistant_content)

        tool_call_only = re.sub(r"<think>.*?</think>\s*", "", assistant_content, flags=re.DOTALL)
        dedupe_key = hash_text(user_content + "||" + tool_call_only)
        if dedupe_key in seen_hashes:
            stats["dropped_duplicate"] += 1
            continue
        seen_hashes.add(dedupe_key)

        cleaned.append({
            "messages": [
                {"role": "system", "content": system_msg["content"].strip()},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content},
            ],
            "source": "apigen",
        })
        stats["kept"] += 1
    c = datetime.datetime.now()
    
    print(f"  APIGen cleaning Time: {c - b}")
    print(f"  APIGen cleaning stats: {dict(stats)}")
    
    return cleaned, stats

apigen_clean, apigen_stats = clean_apigen(os.path.join(RAW_DIR, "apigen_with_think.jsonl"))
write_jsonl(apigen_clean, os.path.join(CLEAN_DIR, "apigen.jsonl"))
manifest["categories"]["apigen"] = {
    "source_files": ["apigen_with_think.jsonl"],
    "rows_out": len(apigen_clean),
    "stats": dict(apigen_stats),
}

len(apigen_clean)

# %%
def clean_synthetic(raw_dir):
    import glob
    pattern_files = sorted(glob.glob(os.path.join(raw_dir, "synthetic_apigen_style*.jsonl"))) + \
                     sorted(glob.glob(os.path.join(raw_dir, "synthetic_no_tool*.jsonl")))

    all_rows = []
    for path in pattern_files:
        rows = load_jsonl(path)
        print(f"  Loaded {len(rows)} rows from {os.path.basename(path)}")
        all_rows.extend(rows)

    cleaned = []
    seen_hashes = set()
    stats = Counter()

    SYSTEM_DEFAULT = (
        "You are a helpful assistant. Use <think></think> to reason privately, "
        "then either call a tool with <tool_call>{...}</tool_call> or answer directly."
    )

    for row in tqdm.tqdm(all_rows):
        query = (row.get("query") or "").strip()
        think = (row.get("think") or "").strip()
        tool_needed = row.get("tool_needed")
        tool_call = row.get("tool_call")
        direct_answer = row.get("direct_answer")

        if not query or len(query) < 5:
            stats["dropped_blank_query"] += 1
            continue
        if not think:
            stats["dropped_no_think"] += 1
            continue

        dedupe_key = hash_text(query)
        if dedupe_key in seen_hashes:
            stats["dropped_duplicate"] += 1
            continue
        seen_hashes.add(dedupe_key)

        assistant_content = f"<think>{think}</think>\n"
        if tool_needed and tool_call:
            assistant_content += f"<tool_call>{json.dumps(tool_call, ensure_ascii=False)}</tool_call>"
        elif direct_answer:
            # assistant_content += direct_answer.strip()
            if isinstance(direct_answer, str):
                assistant_content += direct_answer.strip()
            else:
                assistant_content += json.dumps(direct_answer, ensure_ascii=False)
        else:
            stats["dropped_no_action"] += 1
            continue

        cleaned.append({
            "messages": [
                {"role": "system", "content": SYSTEM_DEFAULT},
                {"role": "user", "content": query},
                {"role": "assistant", "content": assistant_content},
            ],
            "source": "synthetic",
            "tool_needed": bool(tool_needed),
        })
        stats["kept"] += 1
        stats["kept_positive" if tool_needed else "kept_negative"] += 1

    print(f"  Synthetic cleaning stats: {dict(stats)}")
    return cleaned, stats, pattern_files

synthetic_clean, synthetic_stats, synthetic_source_files = clean_synthetic(RAW_DIR)
write_jsonl(synthetic_clean, os.path.join(CLEAN_DIR, "synthetic.jsonl"))
manifest["categories"]["synthetic"] = {
    "source_files": [os.path.basename(p) for p in synthetic_source_files],
    "rows_out": len(synthetic_clean),
    "stats": dict(synthetic_stats),
}
len(synthetic_clean)

# %%
def clean_openhermes(raw_path, limit=None):
    rows = load_jsonl(raw_path)
    print(f"Loaded {len(rows)} raw OpenHermes rows from {raw_path}")
    if limit:
        rows = rows[:limit]

    ROLE_MAP = {"human": "user", "gpt": "assistant", "system": "system"}
    cleaned = []
    seen_hashes = set()
    stats = Counter()

    for row in tqdm.tqdm(rows):
        convo = row.get("conversations", [])
        messages = []
        for turn in convo:
            role = ROLE_MAP.get(turn.get("from"))
            content = (turn.get("value") or "").strip()
            if role is None or not content:
                continue
            messages.append({"role": role, "content": content})

        if len(messages) < 2:
            stats["dropped_too_short"] += 1
            continue
        if not any(m["role"] == "system" for m in messages):
            messages.insert(0, {"role": "system", "content": "You are a helpful assistant."})

        first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
        first_assistant = next((m["content"] for m in messages if m["role"] == "assistant"), "")
        dedupe_key = hash_text(first_user + "||" + first_assistant)
        if dedupe_key in seen_hashes:
            stats["dropped_duplicate"] += 1
            continue
        seen_hashes.add(dedupe_key)

        cleaned.append({"messages": messages, "source": "openhermes"})
        stats["kept"] += 1

    print(f"  OpenHermes cleaning stats: {dict(stats)}")
    return cleaned, stats

openhermes_clean, openhermes_stats = clean_openhermes(os.path.join(RAW_DIR, "openhermes.jsonl"))
write_jsonl(openhermes_clean, os.path.join(CLEAN_DIR, "openhermes.jsonl"))
manifest["categories"]["openhermes"] = {
    "source_files": ["openhermes.jsonl"],
    "rows_out": len(openhermes_clean),
    "stats": dict(openhermes_stats),
}
len(openhermes_clean)

# %%
def clean_openmath(raw_path, max_chars=6000):
    rows = load_jsonl(raw_path)
    print(f"Loaded {len(rows)} raw OpenMath-TIR rows from {raw_path}")

    SYSTEM_DEFAULT = (
        "You are a helpful assistant. Use <think></think> to reason privately, "
        "then either call a tool with <tool_call>{...}</tool_call> or answer directly."
    )

    cleaned = []
    seen_hashes = set()
    stats = Counter()

    for row in tqdm.tqdm(rows):
        problem = (row.get("problem") or "").strip()
        solution = (row.get("generated_solution") or "").strip()
        expected_answer = row.get("expected_answer")

        if not problem or not solution:
            stats["dropped_blank"] += 1
            continue

        # dedupe_key = hash_text(problem)
        # if dedupe_key in seen_hashes:
        #     stats["dropped_duplicate"] += 1
        #     continue
        # seen_hashes.add(dedupe_key)

        solution = solution[:max_chars]
        assistant_content = f"<think>{solution}</think>"
        if expected_answer is not None:
            assistant_content += f"\nFinal answer: {expected_answer}"

        cleaned.append({
            "messages": [
                {"role": "system", "content": SYSTEM_DEFAULT},
                {"role": "user", "content": problem},
                {"role": "assistant", "content": assistant_content},
            ],
            "source": "openmath",
        })
        stats["kept"] += 1

    print(f"  OpenMath-TIR cleaning stats: {dict(stats)}")
    return cleaned, stats

openmath_clean, openmath_stats = clean_openmath(os.path.join(RAW_DIR, "openmathreasoning_tir.jsonl"))
write_jsonl(openmath_clean, os.path.join(CLEAN_DIR, "openmath.jsonl"))
manifest["categories"]["openmath"] = {
    "source_files": ["openmathreasoning_tir.jsonl"],
    "rows_out": len(openmath_clean),
    "stats": dict(openmath_stats),
}
len(openmath_clean)

# %%
TAGS_TO_DEDUPE = [
    "<think>", 
    "</think>", 
    "<tool_call>", 
    "</tool_call>"
]

def clean_tags(text: str) -> str:
    if not text or not isinstance(text, str):
        return text
        
    for tag in TAGS_TO_DEDUPE:
        duplicate_tag = tag + tag
        while duplicate_tag in text:
            text = text.replace(duplicate_tag, tag)
            
        duplicate_with_newline = tag + "\n" + tag
        while duplicate_with_newline in text:
            text = text.replace(duplicate_with_newline, tag)
            
    return text

categories = ["apigen", "synthetic", "openhermes", "openmath"]

for cat in categories:
    path = os.path.join(CLEAN_DIR, f"{cat}.jsonl")
    temp_path = os.path.join(CLEAN_DIR, f"{cat}_cleaned.jsonl")
    
    if not os.path.exists(path):
        print(f"Skipping {cat}: file not found at {path}")
        continue
        
    print(f"Processing {cat}...")
    
    rows_fixed = 0
    total_rows = 0
    
    with open(path, "r", encoding="utf-8") as infile, \
         open(temp_path, "w", encoding="utf-8") as outfile:
        
        for line in infile:
            total_rows += 1
            row = json.loads(line)
            row_changed = False
            
            if "messages" in row:
                for msg in row["messages"]:
                    if msg.get("role") == "assistant" and "content" in msg:
                        original_content = msg["content"]
                        cleaned_content = clean_tags(original_content)
                        
                        if original_content != cleaned_content:
                            msg["content"] = cleaned_content
                            row_changed = True
                            
            if row_changed:
                rows_fixed += 1
                
            _ = outfile.write(json.dumps(row, ensure_ascii=False) + "\n")
            
    print(f"  -> Fixed tags in {rows_fixed} out of {total_rows} rows.")
    
    _ = os.replace(temp_path, path)

print("\nDone! All files have been deduplicated.")

# %%
manifest["run_timestamp"] = datetime.datetime.now().isoformat()
manifest["total_rows"] = sum(c["rows_out"] for c in manifest["categories"].values())

manifest_path = os.path.join(CLEAN_DIR, "manifest.json")
with open(manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)

print(json.dumps(manifest, indent=2))
print(f"\nManifest written -> {manifest_path}")


print("-"*50)
print("\t\t\t\tCLEAN")
print("-"*50)
# %%
import json
import os
import re
import ast
from collections import Counter

CLEAN_DIR = "data/clean"

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)

def parse_tool_call_blob(blob: str):
    blob = blob.strip()
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        pass
    try:
        return ast.literal_eval(blob)
    except (ValueError, SyntaxError):
        return None

def to_canonical(parsed: dict):
    """Map either {'tool_name','tool_arguments'} or {'name','arguments'} -> canonical."""
    if parsed is None:
        return None
    if "tool_name" in parsed:
        name = parsed.get("tool_name")
        args = parsed.get("tool_arguments", {})
    elif "name" in parsed:
        name = parsed.get("name")
        args = parsed.get("arguments", {})
    else:
        return None
    if not name:
        return None
    return {"name": name, "arguments": args}

def standardize_tool_calls_in_content(content: str, stats: Counter):
    matches = TOOL_CALL_RE.findall(content)
    if not matches:
        return content, True

    new_content = content
    all_ok = True
    for raw_blob in matches:
        parsed = parse_tool_call_blob(raw_blob)
        canonical = to_canonical(parsed)
        if canonical is None:
            stats["unparseable_tool_call"] += 1
            all_ok = False
            continue
        canonical_str = json.dumps(canonical, ensure_ascii=False)
        old_block = f"<tool_call>{raw_blob}</tool_call>"
        new_block = f"<tool_call>{canonical_str}</tool_call>"
        new_content = new_content.replace(old_block, new_block, 1)
        stats["standardized_tool_call"] += 1

    return new_content, all_ok

def standardize_file(cat: str):
    path = os.path.join(CLEAN_DIR, f"{cat}.jsonl")
    if not os.path.exists(path):
        print(f"  [!] Missing: {path}")
        return

    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    stats = Counter()
    cleaned_rows = []
    for row in rows:
        messages = row["messages"]
        ok_row = True
        for m in messages:
            if m["role"] == "assistant":
                new_content, ok = standardize_tool_calls_in_content(m["content"], stats)
                m["content"] = new_content
                ok_row = ok_row and ok
        if ok_row:
            cleaned_rows.append(row)
        else:
            stats["dropped_unparseable_row"] += 1

    with open(path, "w") as f:
        for r in cleaned_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"{cat}: {len(rows)} -> {len(cleaned_rows)} rows after standardization. Stats: {dict(stats)}")
    return dict(stats)

standardize_stats = {}
for cat in ["apigen", "synthetic"]:
    standardize_stats[cat] = standardize_file(cat)

for cat in ["openhermes", "openmath"]:
    path = os.path.join(CLEAN_DIR, f"{cat}.jsonl")
    with open(path) as f:
        sample = f.readline()
    has_tool_call = "<tool_call>" in sample
    print(f"{cat}: skipped standardization (has_tool_call_in_first_row={has_tool_call})")

# %%
for cat in ["apigen", "synthetic"]:
    path = os.path.join(CLEAN_DIR, f"{cat}.jsonl")
    with open(path) as f:
        first_line = json.loads(f.readline())
    assistant_content = next(m["content"] for m in first_line["messages"] if m["role"] == "assistant")
    print(f"\n=== {cat} (post-standardization) ===")
    print(assistant_content[:400])

# %% [markdown]
# ## histograms
print("-"*50)
print("\t\t\t\thistograms")
print("-"*50)
# %%
import json
import os
import pandas as pd
from transformers import AutoTokenizer

CLEAN_DIR = "data/clean"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# %%
def load_jsonl(path, limit=None):
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def count_tokens_for_row(row):
    try:
        rendered = tokenizer.apply_chat_template(row["messages"], tokenize=False)
        return len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
    except Exception:
        return None

SAMPLE_SIZE = {"apigen": 10000, "synthetic": 10000, "openhermes": 10000, "openmath": 10000}

token_records = []
for cat, limit in SAMPLE_SIZE.items():
    path = os.path.join(CLEAN_DIR, f"{cat}.jsonl")
    rows = load_jsonl(path, limit=limit)
    print(f"Tokenizing {cat}: {len(rows)} rows (sampled={'yes' if limit else 'no'})...")
    for row in tqdm.tqdm(rows,desc=f"Processing {cat} "):
        n_tok = count_tokens_for_row(row)
        if n_tok is not None:
            token_records.append({"category": cat, "n_tokens": n_tok})

# %%
df_tokens = pd.DataFrame(token_records)
df_tokens.to_csv("./logs/output/token_length_stats.csv", index=False)
print(f"\nTotal rows tokenized: {len(df_tokens)}")

# %%
percentiles = [0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
summary = df_tokens.groupby("category")["n_tokens"].describe(percentiles=percentiles)
print(summary)
summary.to_csv("./logs/output/token_length_summary.csv")

for max_len in [1024, 2048, 3072, 4096, 8192]:
    pct_over = df_tokens.groupby("category")["n_tokens"].apply(lambda s: (s > max_len).mean() * 100)
    print(f"\n% of rows EXCEEDING max_length={max_len}:")
    print(pct_over.round(2))

# %%
print("-"*50)
print("\t\t\t\t Set it to 2048")
print("-"*50)
# int(summary['95%']['openmath'])

# %%
import json
import os
import shutil
import tqdm
from transformers import AutoTokenizer

CLEAN_DIR = "data/clean"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
TOKEN_THRESHOLD = 2032

old_path = os.path.join(CLEAN_DIR, "openmath.jsonl")
backup_path = os.path.join(CLEAN_DIR, "openmathold.jsonl")

if os.path.exists(old_path) and not os.path.exists(backup_path):
    shutil.move(old_path, backup_path)
    print(f"Renamed {old_path} -> {backup_path}")
elif os.path.exists(backup_path):
    print(f"Backup already exists at {backup_path}, using it as source.")
else:
    raise FileNotFoundError("No openmath.jsonl or openmathold.jsonl found.")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def count_tokens(row):
    rendered = tokenizer.apply_chat_template(row["messages"], tokenize=False)
    return len(tokenizer(rendered, add_special_tokens=False)["input_ids"])

# %%
kept, dropped = [], 0
with open(backup_path) as f:
    for line in tqdm.tqdm(f, desc="Line",unit=" /50000 lines"):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        n_tok = count_tokens(row)
        if n_tok <= TOKEN_THRESHOLD:
            kept.append(row)
        else:
            dropped += 1

# %%
new_path = os.path.join(CLEAN_DIR, "openmath.jsonl")
with open(new_path, "w") as f:
    for r in kept:
        _ = f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"openmath.jsonl: {len(kept) + dropped} -> {len(kept)} rows kept ({dropped} dropped, threshold={TOKEN_THRESHOLD} tokens)")

# %%
import pandas as pd

new_token_counts = [count_tokens(r) for r in kept]
s = pd.Series(new_token_counts)
print(s.describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99, 1.0]))

for max_len in [1024, 2048]:
    pct_over = (s > max_len).mean() * 100
    print(f"% of filtered openmath rows exceeding max_length={max_len}: {pct_over:.2f}")

# %% [markdown]
# ## Sample Check

# %%
for cat in ["apigen", "synthetic", "openhermes", "openmath"]:
    path = os.path.join(CLEAN_DIR, f"{cat}.jsonl")
    with open(path) as f:
        first_line = f.readline()
    print(f"\n=== {cat} sample ===")
    print(json.dumps(json.loads(first_line), indent=2))

# %%
import os
import json

CLEAN_DIR = "./data/clean" 

categories = ["apigen", "synthetic", "openhermes", "openmath"]
manifest_data = {
    "dataset_name": "MyDataset",
    "files": {}
}

for cat in categories:
    path = os.path.join(CLEAN_DIR, f"{cat}.jsonl")
    if os.path.exists(path):
        file_size = os.path.getsize(path)
        with open(path, 'r', encoding='utf-8') as f:
            record_count = sum(1 for _ in f)
            
        manifest_data["files"][cat] = {
            "path": path,
            "status": "found",
            "size_bytes": file_size,
            "record_count": record_count
        }
    else:
        manifest_data["files"][cat] = {
            "path": path,
            "status": "missing"
        }

manifest_output_path = os.path.join(CLEAN_DIR, "manifest.json")

with open(manifest_output_path, "w", encoding="utf-8") as out_file:
    json.dump(manifest_data, out_file, indent=4)

print(f"Manifest successfully created at: {manifest_output_path}")

# %%



