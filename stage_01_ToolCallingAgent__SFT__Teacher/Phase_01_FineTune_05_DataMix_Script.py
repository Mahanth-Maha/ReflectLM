#!/usr/bin/env python
import argparse
import json
import os
import random
from collections import Counter


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def compute_max_total(pool_sizes: dict, pcts: dict):
    """Find the largest --total achievable with zero oversampling: for each
    category, total_max_i = pool_size_i / pct_i. The binding constraint is
    the minimum of these."""
    candidates = {cat: pool_sizes[cat] / pcts[cat] for cat in pcts if pcts[cat] > 0}
    binding_cat = min(candidates, key=candidates.get)
    return int(candidates[binding_cat]), binding_cat


def sample_rows(rows, n_needed, seed, allow_oversample, cat_name):
    random.Random(seed).shuffle(rows)
    available = len(rows)

    if n_needed <= available:
        return rows[:n_needed], False

    if not allow_oversample:
        raise ValueError(
            f"[{cat_name}] Need {n_needed} rows but only {available} available, "
            f"and --allow_oversample was not passed. Reduce --total or pass --allow_oversample."
        )

    # Oversample with repetition (cycle through shuffled pool as many times as needed)
    reps = (n_needed // available) + 1
    oversampled = (rows * reps)[:n_needed]
    return oversampled, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_dir", default="data/clean")
    ap.add_argument("--out_dir", default="data/final")
    ap.add_argument("--total", type=int, default=None,
                     help="Final dataset size. If omitted, auto-computed as the max "
                          "achievable with zero oversampling given current pool sizes.")
    ap.add_argument("--apigen_pct", type=float, default=0.25)
    ap.add_argument("--synthetic_pct", type=float, default=0.65)
    ap.add_argument("--openmath_pct", type=float, default=0.05)
    ap.add_argument("--hermes_pct", type=float, default=0.05)
    ap.add_argument("--validation_frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow_oversample", action="store_true")
    args = ap.parse_args()

    pcts = {
        "apigen": args.apigen_pct,
        "synthetic": args.synthetic_pct,
        "openmath": args.openmath_pct,
        "hermes": args.hermes_pct,
    }
    pct_sum = sum(pcts.values())
    if abs(pct_sum - 1.0) > 1e-6:
        raise ValueError(f"Percentages must sum to 1.0, got {pct_sum}")

    file_map = {
        "apigen": os.path.join(args.clean_dir, "apigen.jsonl"),
        "synthetic": os.path.join(args.clean_dir, "synthetic.jsonl"),
        "openmath": os.path.join(args.clean_dir, "openmath.jsonl"),
        "hermes": os.path.join(args.clean_dir, "openhermes.jsonl"),
    }

    print("Loading source files...")
    pools = {}
    for cat, path in file_map.items():
        rows = load_jsonl(path)
        pools[cat] = rows
        print(f"  {cat:<10} {len(rows):>8} rows  <- {path}")

    pool_sizes = {cat: len(rows) for cat, rows in pools.items()}

    if args.total is None:
        auto_total, binding_cat = compute_max_total(pool_sizes, pcts)
        args.total = auto_total
        print(f"\n--total not specified. Auto-computed max zero-oversample total: "
              f"{args.total} (binding constraint: '{binding_cat}')")

    print(f"\nTarget total: {args.total}")
    print(f"Mix proportions: {pcts}")

    target_counts = {cat: round(args.total * pct) for cat, pct in pcts.items()}
    print(f"Target row counts per category: {target_counts}")

    final_rows = []
    oversample_flags = {}
    for cat, n_needed in target_counts.items():
        sampled, was_oversampled = sample_rows(
            pools[cat], n_needed, args.seed, args.allow_oversample, cat
        )
        oversample_flags[cat] = was_oversampled
        for r in sampled:
            r["mix_source"] = cat
        final_rows.extend(sampled)
        flag = " (OVERSAMPLED)" if was_oversampled else ""
        print(f"  {cat:<10} sampled {len(sampled)}/{pool_sizes[cat]} available{flag}")

    random.Random(args.seed).shuffle(final_rows)

    n_val = int(len(final_rows) * args.validation_frac)
    val_rows = final_rows[:n_val]
    train_rows = final_rows[n_val:]

    train_path = os.path.join(args.out_dir, "train.jsonl")
    val_path = os.path.join(args.out_dir, "val.jsonl")
    write_jsonl(train_rows, train_path)
    write_jsonl(val_rows, val_path)

    train_source_counts = dict(Counter(r["mix_source"] for r in train_rows))
    val_source_counts = dict(Counter(r["mix_source"] for r in val_rows))

    manifest = {
        "total_requested": args.total,
        "total_actual": len(final_rows),
        "mix_pcts": pcts,
        "target_counts": target_counts,
        "pool_sizes": pool_sizes,
        "oversampled": oversample_flags,
        "seed": args.seed,
        "validation_frac": args.validation_frac,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_source_counts": train_source_counts,
        "val_source_counts": val_source_counts,
        "train_path": train_path,
        "val_path": val_path,
    }
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDONE.")
    print(f"  Train: {len(train_rows)} rows -> {train_path}")
    print(f"  Val:   {len(val_rows)} rows -> {val_path}")
    print(f"  Manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
    
""" 

nohup python Phase_01_FineTune_05_DataMix_Script.py \
    --clean_dir data/clean \
    --out_dir data/final \
    --apigen_pct 0.25 --synthetic_pct 0.65 --openmath_pct 0.05 --hermes_pct 0.05 \
    --validation_frac 0.05 \
    --seed 24004 \
    > logs/scripts/01_05_Data_Mix.log 2>&1 &



"""