import argparse
import json
import os
import random
import sqlite3
from collections import Counter, defaultdict

from harness.runlog import RunLogger

VENUE_WEIGHTS = {
    "NEURIPS": 0.22,
    "ICML": 0.15,
    "EMNLP": 0.13,
    "ICLR": 0.12,
    "ACL": 0.11,
    "CVPR": 0.09,
    "ECCV": 0.07,
    "AAAI": 0.07,
    "COLM": 0.04,
}

LENGTH_WEIGHTS = {
    "short": 0.30,
    "medium": 0.45,
    "long": 0.25,
}


def length_bucket(word_count):
    if word_count < 5500:
        return "short"
    if word_count < 9500:
        return "medium"
    return "long"


def exact_quotas(total, weights):
    raw = {k: total * w for k, w in weights.items()}
    counts = {k: int(v) for k, v in raw.items()}
    rem = total - sum(counts.values())
    for k in sorted(weights, key=lambda x: raw[x] - counts[x], reverse=True)[:rem]:
        counts[k] += 1
    return counts


def select_2d_stratified(rows, total, rng):
    v_quotas = exact_quotas(total, VENUE_WEIGHTS)
    by_vl = defaultdict(list)
    for r in rows:
        by_vl[(r["venue"], r["len_bucket"])].append(r)
    for k in by_vl:
        rng.shuffle(by_vl[k])

    selected = []
    used = set()
    for venue, vq in v_quotas.items():
        l_quotas = exact_quotas(vq, LENGTH_WEIGHTS)
        v_picked = []
        for lb, lq in l_quotas.items():
            for r in by_vl[(venue, lb)][:lq]:
                if r["id"] not in used:
                    v_picked.append(r)
                    used.add(r["id"])
        if len(v_picked) < vq:
            v_rest = [r for r in rows if r["venue"] == venue and r["id"] not in used]
            rng.shuffle(v_rest)
            for r in v_rest[: vq - len(v_picked)]:
                v_picked.append(r)
                used.add(r["id"])
        selected.extend(v_picked)

    if len(selected) < total:
        rest = [r for r in rows if r["id"] not in used]
        rng.shuffle(rest)
        for r in rest[: total - len(selected)]:
            selected.append(r)
            used.add(r["id"])
    return selected


def select_1d_length(rows, total, rng):
    l_quotas = exact_quotas(total, LENGTH_WEIGHTS)
    by_l = defaultdict(list)
    for r in rows:
        by_l[r["len_bucket"]].append(r)
    for k in by_l:
        rng.shuffle(by_l[k])
    selected = []
    used = set()
    for lb, lq in l_quotas.items():
        for r in by_l[lb][:lq]:
            if r["id"] not in used:
                selected.append(r)
                used.add(r["id"])
    if len(selected) < total:
        rest = [r for r in rows if r["id"] not in used]
        rng.shuffle(rest)
        for r in rest[: total - len(selected)]:
            selected.append(r)
            used.add(r["id"])
    return selected


def summarize(rows):
    words = [r["word_count"] for r in rows]
    words_sorted = sorted(words)
    n = len(words)
    return {
        "n": n,
        "venues": dict(Counter(r["venue"] for r in rows)),
        "length_buckets": dict(Counter(r["len_bucket"] for r in rows)),
        "words_min": words_sorted[0] if n else 0,
        "words_median": words_sorted[n // 2] if n else 0,
        "words_mean": round(sum(words) / n, 1) if n else 0,
        "words_max": words_sorted[-1] if n else 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/papers/store.sqlite")
    ap.add_argument("--out-splits", default="data/papers/splits.json")
    ap.add_argument("--out-report", default="data/papers/split_report.json")
    ap.add_argument("--min-words", type=int, default=2000)
    ap.add_argument("--max-words", type=int, default=16000)
    ap.add_argument("--min-sections", type=int, default=4)
    ap.add_argument("--train-n", type=int, default=1000)
    ap.add_argument("--dev-n", type=int, default=50)
    ap.add_argument("--eval-in-n", type=int, default=120)
    ap.add_argument("--eval-ood-n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-dir", default="logs")
    args = ap.parse_args()

    logger = RunLogger("data", "build_splits", args.log_dir)

    rng = random.Random(args.seed)
    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    raw = conn.execute(
        """
        SELECT id, target_split, venue, yymm, word_count, est_tokens, section_count, table_count
        FROM papers
        WHERE status = 'ok' AND word_count BETWEEN ? AND ? AND section_count >= ?
        """,
        (args.min_words, args.max_words, args.min_sections),
    ).fetchall()

    pools = defaultdict(list)
    for r in raw:
        item = dict(r)
        item["len_bucket"] = length_bucket(item["word_count"])
        pools[item["target_split"]].append(item)

    dev_sel = select_2d_stratified(pools["dev"], min(args.dev_n, len(pools["dev"])), rng)
    eval_in_sel = select_2d_stratified(pools["eval_in_domain"], min(args.eval_in_n, len(pools["eval_in_domain"])), rng)
    eval_ood_sel = select_1d_length(pools["eval_ood"], min(args.eval_ood_n, len(pools["eval_ood"])), rng)
    train_sel = select_2d_stratified(pools["train"], min(args.train_n, len(pools["train"])), rng)

    conn.execute("UPDATE papers SET final_split = NULL")
    for name, group in [
        ("dev", dev_sel),
        ("eval_in_domain", eval_in_sel),
        ("eval_ood", eval_ood_sel),
        ("train", train_sel),
    ]:
        conn.executemany(
            "UPDATE papers SET final_split = ? WHERE id = ?",
            [(name, r["id"]) for r in group],
        )
    conn.commit()
    conn.close()

    splits = {
        "dev": [r["id"] for r in dev_sel],
        "eval_in_domain": [r["id"] for r in eval_in_sel],
        "eval_ood": [r["id"] for r in eval_ood_sel],
        "train": [r["id"] for r in train_sel],
    }
    report = {
        "dev": summarize(dev_sel),
        "eval_in_domain": summarize(eval_in_sel),
        "eval_ood": summarize(eval_ood_sel),
        "train": summarize(train_sel),
    }

    os.makedirs(os.path.dirname(args.out_splits), exist_ok=True)
    with open(args.out_splits, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    with open(args.out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    counts = {k: v["n"] for k, v in report.items()}
    logger.info(json.dumps(counts))
    logger.finish(status="ok", metrics=counts, extra={"splits": args.out_splits, "report": args.out_report})


if __name__ == "__main__":
    main()
