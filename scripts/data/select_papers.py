import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict

from harness.runlog import RunLogger

ALLOWED_LICENSES = {
    "http://creativecommons.org/licenses/by/4.0/",
    "http://creativecommons.org/licenses/by-sa/4.0/",
    "http://creativecommons.org/publicdomain/zero/1.0/",
}

ML_CATS = {"cs.CL", "cs.LG", "cs.AI", "cs.CV", "cs.IR", "stat.ML"}
OOD_CATS = {"cs.RO", "q-bio.NC", "q-bio.QM", "q-bio.GN", "physics.comp-ph", "quant-ph"}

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

VENUE_RE = re.compile(
    r"\b(NeurIPS|ICML|ICLR|CVPR|ECCV|AAAI|ACL|EMNLP|COLM)\b",
    re.IGNORECASE,
)

TOPIC_RE = re.compile(
    r"\b(pre-?training|post-?training|fine-?tun\w*|RLHF|GRPO|DPO|PPO|SFT|LoRA|"
    r"benchmark\w*|evaluation|tool[- ]?call\w*|function[- ]?call\w*|agent\w*|"
    r"reasoning|quantiz\w*|distill\w*|alignment|LLM|large language model|"
    r"vision[- ]?language|multimodal|long[- ]?context|scaling law)\b",
    re.IGNORECASE,
)

PAGES_RE = re.compile(r"(\d+)\s*pages?", re.IGNORECASE)


def page_bucket(pages):
    if pages is None:
        return "unknown"
    if pages <= 9:
        return "short"
    if pages <= 15:
        return "medium"
    return "long"


def venue_quotas(total):
    raw = {v: total * w for v, w in VENUE_WEIGHTS.items()}
    counts = {v: int(val) for v, val in raw.items()}
    rem = total - sum(counts.values())
    order = sorted(VENUE_WEIGHTS, key=lambda v: raw[v] - counts[v], reverse=True)
    for v in order[:rem]:
        counts[v] += 1
    return counts


def pick_balanced_pages(items, n, rng):
    by_bucket = defaultdict(list)
    for it in items:
        by_bucket[it["page_bucket"]].append(it)
    for b in by_bucket:
        rng.shuffle(by_bucket[b])
        by_bucket[b].sort(key=lambda x: x["topic_hits"], reverse=True)
        top_cut = max(len(by_bucket[b]) // 2, n)
        pool = by_bucket[b][:top_cut]
        rng.shuffle(pool)
        by_bucket[b] = pool + by_bucket[b][top_cut:]

    targets = {"short": 0.25, "medium": 0.35, "long": 0.20, "unknown": 0.20}
    picked = []
    used = set()
    for b, frac in targets.items():
        k = int(round(n * frac))
        for it in by_bucket[b][:k]:
            if it["id"] not in used and len(picked) < n:
                picked.append(it)
                used.add(it["id"])

    leftovers = [it for it in items if it["id"] not in used]
    rng.shuffle(leftovers)
    for it in leftovers:
        if len(picked) >= n:
            break
        picked.append(it)
        used.add(it["id"])
    return picked


def sample_by_venue(pool_by_venue, total, exclude_ids, rng):
    quotas = venue_quotas(total)
    chosen = []
    for v, q in quotas.items():
        avail = [it for it in pool_by_venue[v] if it["id"] not in exclude_ids]
        got = pick_balanced_pages(avail, q, rng)
        chosen.extend(got)
        for it in got:
            exclude_ids.add(it["id"])
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default="data/arxiv_meta/arxiv-metadata-oai-snapshot.json")
    ap.add_argument("--out", default="data/papers/candidates.jsonl")
    ap.add_argument("--summary", default="data/papers/selection_summary.json")
    ap.add_argument("--train-n", type=int, default=1350)
    ap.add_argument("--dev-n", type=int, default=75)
    ap.add_argument("--eval-in-n", type=int, default=165)
    ap.add_argument("--eval-ood-n", type=int, default=45)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-dir", default="logs")
    args = ap.parse_args()

    logger = RunLogger("data", "select_papers", args.log_dir)
    logger.info(f"scanning {args.snapshot}")

    rng = random.Random(args.seed)
    train_pool = defaultdict(list)
    eval_pool = defaultdict(list)
    ood_pool = []

    with open(args.snapshot, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            aid = d.get("id", "")
            if len(aid) < 4 or not aid[:4].isdigit():
                continue
            yymm = aid[:4]
            if "2301" <= yymm <= "2512":
                window = "train"
            elif yymm >= "2604":
                window = "eval"
            else:
                continue

            lic = d.get("license") or ""
            if lic not in ALLOWED_LICENSES:
                continue

            cats = set((d.get("categories") or "").split())
            is_ml = bool(cats & ML_CATS)
            is_ood = (not is_ml) and bool(cats & OOD_CATS)
            if not (is_ml or is_ood):
                continue

            comments = (d.get("comments") or "") + " " + (d.get("journal-ref") or "")
            pm = PAGES_RE.search(comments)
            pages = int(pm.group(1)) if pm else None
            if pages is not None and not (4 <= pages <= 25):
                continue

            rec = {
                "id": aid,
                "title": " ".join((d.get("title") or "").split()),
                "authors": " ".join((d.get("authors") or "").split()),
                "categories": d.get("categories") or "",
                "license": lic,
                "yymm": yymm,
                "pages_meta": pages,
                "page_bucket": page_bucket(pages),
                "abstract": " ".join((d.get("abstract") or "").split()),
            }

            if is_ood and window == "eval":
                rec["venue"] = "OOD"
                rec["topic_hits"] = 0
                ood_pool.append(rec)
                continue

            if not is_ml:
                continue

            vm = VENUE_RE.findall(comments)
            if not vm:
                continue
            venue = vm[0].upper()
            if venue not in VENUE_WEIGHTS:
                continue

            text = rec["title"] + " " + rec["abstract"]
            hits = len(set(m.lower() for m in TOPIC_RE.findall(text)))
            if hits < 1:
                continue

            rec["venue"] = venue
            rec["topic_hits"] = hits
            if window == "train":
                train_pool[venue].append(rec)
            else:
                eval_pool[venue].append(rec)

    used = set()
    dev_rows = sample_by_venue(eval_pool, args.dev_n, used, rng)
    eval_in_rows = sample_by_venue(eval_pool, args.eval_in_n, used, rng)
    rng.shuffle(ood_pool)
    eval_ood_rows = pick_balanced_pages(ood_pool, args.eval_ood_n, rng)
    train_rows = sample_by_venue(train_pool, args.train_n, used, rng)

    rng.shuffle(train_rows)

    for r in dev_rows:
        r["target_split"] = "dev"
    for r in eval_in_rows:
        r["target_split"] = "eval_in_domain"
    for r in eval_ood_rows:
        r["target_split"] = "eval_ood"
    for r in train_rows:
        r["target_split"] = "train"

    ordered = dev_rows + eval_in_rows + eval_ood_rows + train_rows

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "counts": {
            "dev": len(dev_rows),
            "eval_in_domain": len(eval_in_rows),
            "eval_ood": len(eval_ood_rows),
            "train": len(train_rows),
            "total": len(ordered),
        },
        "venues": {
            "dev": dict(Counter(r["venue"] for r in dev_rows)),
            "eval_in_domain": dict(Counter(r["venue"] for r in eval_in_rows)),
            "train": dict(Counter(r["venue"] for r in train_rows)),
        },
        "page_buckets": {
            "dev": dict(Counter(r["page_bucket"] for r in dev_rows)),
            "eval_in_domain": dict(Counter(r["page_bucket"] for r in eval_in_rows)),
            "eval_ood": dict(Counter(r["page_bucket"] for r in eval_ood_rows)),
            "train": dict(Counter(r["page_bucket"] for r in train_rows)),
        },
    }
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(json.dumps(summary["counts"]))
    logger.finish(status="ok", metrics=summary["counts"], extra={"out": args.out, "summary": args.summary})


if __name__ == "__main__":
    main()
