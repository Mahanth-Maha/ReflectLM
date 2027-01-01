import argparse
import json
import os
import random
import re
import sqlite3

from harness.env import build_paper_registry
from harness.notes import NoteWorkspace
from harness.papers import PaperStore
from harness.runlog import RunLogger

NUM_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?%\b")


def build_microtasks(store_dir, out_micro, out_dev, n_micro=200, n_dev=50, seed=42):
    rng = random.Random(seed)
    db_path = os.path.join(store_dir, "store.sqlite")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT id, target_split, venue, title, word_count, line_count, section_count, table_count, meta_path
        FROM papers
        WHERE status = 'ok' AND word_count >= 2000 AND section_count >= 4
        ORDER BY id
        """
    ).fetchall()
    conn.close()

    dev_papers = [dict(r) for r in rows if r["target_split"] == "dev"]
    pool = dev_papers if len(dev_papers) >= 20 else [dict(r) for r in rows]
    if not pool:
        raise RuntimeError("no parsed papers available in store.sqlite")

    store = PaperStore(store_dir)
    dummy_ws = NoteWorkspace(os.path.join(store_dir, "_tmp_schema"))
    reg = build_paper_registry(store, dummy_ws)
    all_tools = reg.schemas()

    metas = {}
    for p in pool:
        with open(p["meta_path"], "r", encoding="utf-8") as f:
            metas[p["id"]] = json.load(f)

    micro = []
    idx = 0

    def next_paper():
        nonlocal idx
        p = pool[idx % len(pool)]
        idx += 1
        return p, metas[p["id"]]

    def add_task(kind, prompt, gold_calls, paper_id=""):
        micro.append({
            "id": f"micro_{len(micro) + 1:04d}",
            "kind": kind,
            "paper_id": paper_id,
            "prompt": prompt,
            "tools": all_tools,
            "gold_calls": gold_calls,
        })

    for _ in range(30):
        p, _ = next_paper()
        add_task(
            "open_by_id",
            f"Open arXiv paper {p['id']} so we can inspect its sections and outline.",
            [{"name": "open_paper", "arguments": {"paper_ref": p["id"]}}],
            p["id"],
        )

    for _ in range(20):
        p, _ = next_paper()
        url = f"https://arxiv.org/abs/{p['id']}"
        add_task(
            "open_by_url",
            f"Please load the paper at {url} and show me its outline.",
            [{"name": "open_paper", "arguments": {"paper_ref": url}}],
            p["id"],
        )

    for _ in range(25):
        p, _ = next_paper()
        add_task(
            "reject_title_abstain",
            f"Open the paper titled \"{p['title']}\" and summarize its abstract.",
            [],
            p["id"],
        )

    for _ in range(30):
        p, meta = next_paper()
        outline = meta.get("outline") or []
        sec = outline[min(2, len(outline) - 1)]
        s = sec["start_line"]
        e = min(sec["end_line"], s + 40)
        add_task(
            "read_lines",
            f"Read lines {s} to {e} from paper {p['id']}.",
            [{"name": "read_lines", "arguments": {"paper_id": p["id"], "start": s, "end": e}}],
            p["id"],
        )

    for _ in range(30):
        p, meta = next_paper()
        raw, _ = store.raw_text(p["id"])
        nums = NUM_TOKEN_RE.findall(raw)
        term = nums[0] if nums else (meta.get("venue") or "accuracy")
        add_task(
            "grep_paper",
            f"Search paper {p['id']} for occurrences of \"{term}\" using grep.",
            [{"name": "grep_paper", "arguments": {"paper_id": p["id"], "pattern": term}}],
            p["id"],
        )

    for _ in range(25):
        p, meta = next_paper()
        words = [w for w in re.findall(r"[A-Za-z]{5,}", meta.get("title", ""))][:3]
        q = " ".join(words) if words else "main results"
        add_task(
            "find_passages",
            f"Find the top 3 passages relevant to \"{q}\" in paper {p['id']}.",
            [{"name": "find_passages", "arguments": {"paper_id": p["id"], "query": q, "k": 3}}],
            p["id"],
        )

    table_papers = [p for p in pool if p["table_count"] >= 1]
    for i in range(20):
        if table_papers:
            p = table_papers[i % len(table_papers)]
            if i % 2 == 0:
                add_task(
                    "list_tables",
                    f"List all tables available in paper {p['id']}.",
                    [{"name": "list_tables", "arguments": {"paper_id": p["id"]}}],
                    p["id"],
                )
            else:
                add_task(
                    "read_table",
                    f"Read table 1 from paper {p['id']}.",
                    [{"name": "read_table", "arguments": {"paper_id": p["id"], "index": 1}}],
                    p["id"],
                )
        else:
            p, _ = next_paper()
            add_task(
                "list_library",
                "List the papers currently stored in the local library.",
                [{"name": "list_library", "arguments": {}}],
                p["id"],
            )

    chitchat = [
        "Hi there, how are you doing today?",
        "What is the difference between precision and recall in classification?",
        "Explain what cosine learning rate decay does in two sentences.",
        "Can you remind me what LoRA stands for?",
        "Thanks, that makes sense!",
    ]
    for i in range(20):
        if i < 10:
            p, _ = next_paper()
            slug = p["id"].replace(".", "_")
            add_task(
                "write_note",
                f"Save a placeholder note to notes/{slug}.md with content \"# {p['id']} Notes\".",
                [{"name": "write_note", "arguments": {"path": f"notes/{slug}.md", "content": f"# {p['id']} Notes"}}],
                p["id"],
            )
        else:
            add_task("abstain_general", chitchat[(i - 10) % len(chitchat)], [], "")

    rng.shuffle(micro)
    micro = micro[:n_micro]

    os.makedirs(os.path.dirname(out_micro), exist_ok=True)
    with open(out_micro, "w", encoding="utf-8") as f:
        for row in micro:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    dev_tasks = []
    for p in pool[:n_dev]:
        slug = p["id"].replace(".", "_")
        dev_tasks.append({
            "task_id": f"dev_sum_{slug}",
            "task_type": "summary",
            "paper_id": p["id"],
            "venue": p["venue"],
            "prompt": (
                f"Read arXiv paper {p['id']} using your tools and write a structured Markdown summary "
                f"saved to notes/{slug}.md with sections TL;DR, Problem, Method, Key Results, Limitations, "
                f"and Why It Matters. Cite line ranges like [L120-128] for method and result claims."
            ),
        })
        dev_tasks.append({
            "task_id": f"dev_unans_{slug}",
            "task_type": "qa",
            "unanswerable": True,
            "paper_id": p["id"],
            "venue": p["venue"],
            "prompt": (
                f"In arXiv paper {p['id']}, what exact USD electricity bill did the authors pay "
                f"to their local utility company during training? Check the paper before answering."
            ),
        })

    os.makedirs(os.path.dirname(out_dev), exist_ok=True)
    with open(out_dev, "w", encoding="utf-8") as f:
        for row in dev_tasks:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {"microtasks": len(micro), "dev_tasks": len(dev_tasks), "papers_used": len(pool)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="data/papers")
    ap.add_argument("--out-micro", default="data/bench/harness_microtasks.jsonl")
    ap.add_argument("--out-dev", default="data/bench/paper_dev_tasks.jsonl")
    ap.add_argument("--n-micro", type=int, default=200)
    ap.add_argument("--n-dev", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-dir", default="logs")
    args = ap.parse_args()

    logger = RunLogger("eval", "build_microtasks", args.log_dir)
    info = build_microtasks(args.store, args.out_micro, args.out_dev, args.n_micro, args.n_dev, args.seed)
    logger.info(json.dumps(info))
    logger.finish(status="ok", metrics=info)


if __name__ == "__main__":
    main()
