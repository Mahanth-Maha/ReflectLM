#!/usr/bin/env python
import argparse
import json
import logging
import os
from datetime import datetime, timezone

from datasets import load_dataset

APIGEN_MIRROR = "eitanturok/Salesforce-xlam-function-calling-60k"
APIGEN_GATED = "Salesforce/xlam-function-calling-60k"
OPENMATH_REPO = "nvidia/OpenMathReasoning"
OPENMATH_TIR_SPLIT = "tir"
OPENHERMES_REPO = "teknium/OpenHermes-2.5"

logger = logging.getLogger("download_datasets")


def setup_logging(verbose: bool):
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def already_done(out_path: str, force: bool) -> bool:
    if os.path.exists(out_path) and not force:
        logger.info(f"Skipping (exists): {out_path}  [use --force to re-download]")
        return True
    return False


def download_apigen(out_dir, token, force) -> dict:
    out_path = os.path.join(out_dir, "apigen.jsonl")
    if already_done(out_path, force):
        return {"status": "skipped_existing", "path": out_path}

    for repo, needs_token in [(APIGEN_MIRROR, False), (APIGEN_GATED, True)]:
        try:
            logger.info(f"Trying APIGen source: {repo}")
            ds = load_dataset(repo, split="train", token=token if needs_token else None)
            ds.to_json(out_path, orient="records", lines=True)
            logger.info(f"  Saved {len(ds)} rows -> {out_path} (source={repo})")
            return {"status": "ok", "source": repo, "rows": len(ds), "path": out_path}
        except Exception as e:
            logger.warning(f"  Failed on {repo}: {e}")

    logger.error(
        "All APIGen sources failed. If using the gated repo, visit "
        f"https://huggingface.co/datasets/{APIGEN_GATED} and click 'Agree and access "
        "repository', then set HF_TOKEN and re-run with --force."
    )
    return {"status": "failed", "path": out_path}


def download_openmathreasoning_tir(out_dir, token, limit, force) -> dict:
    out_path = os.path.join(out_dir, "openmathreasoning_tir.jsonl")
    if already_done(out_path, force):
        return {"status": "skipped_existing", "path": out_path}

    try:
        logger.info(f"Loading {OPENMATH_REPO} split='{OPENMATH_TIR_SPLIT}' ...")
        tir_ds = load_dataset(OPENMATH_REPO, split=OPENMATH_TIR_SPLIT, token=token)
    except Exception as e:
        logger.error(f"Failed to load {OPENMATH_REPO} split='{OPENMATH_TIR_SPLIT}': {e}")
        return {"status": "failed", "path": out_path}

    logger.info(f"Loaded {len(tir_ds)} TIR rows. Columns: {tir_ds.column_names}")

    if len(tir_ds) > limit:
        tir_ds = tir_ds.select(range(limit))

    tir_ds.to_json(out_path, orient="records", lines=True)
    logger.info(f"Saved {len(tir_ds)} TIR rows -> {out_path}")
    return {"status": "ok", "rows": len(tir_ds), "path": out_path}


def download_openhermes(out_dir, token, force) -> dict:
    out_path = os.path.join(out_dir, "openhermes.jsonl")
    if already_done(out_path, force):
        return {"status": "skipped_existing", "path": out_path}

    try:
        logger.info(f"Loading {OPENHERMES_REPO} (this is ~1M rows, may take a few minutes)...")
        ds = load_dataset(OPENHERMES_REPO, split="train", token=token)
    except Exception as e:
        logger.error(f"Failed to load {OPENHERMES_REPO}: {e}")
        return {"status": "failed", "path": out_path}

    logger.info(f"Writing {len(ds)} rows to {out_path} in chunks...")
    chunk_size = 50000
    with open(out_path, "w") as f:
        for start in range(0, len(ds), chunk_size):
            chunk = ds.select(range(start, min(start + chunk_size, len(ds))))
            for row in chunk:
                f.write(json.dumps(row) + "\n")
            logger.debug(f"  wrote rows {start}-{start+len(chunk)}")

    logger.info(f"Saved {len(ds)} rows -> {out_path}")
    return {"status": "ok", "rows": len(ds), "path": out_path}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/raw")
    ap.add_argument("--openmathreasoning_limit", type=int, default=50000)
    ap.add_argument("--force", action="store_true", help="Re-download even if output file exists.")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    setup_logging(args.verbose)
    os.makedirs(args.out_dir, exist_ok=True)
    token = os.environ.get("HF_TOKEN")
    if token:
        logger.info("HF_TOKEN detected in environment.")
    else:
        logger.info("No HF_TOKEN set (fine unless the gated APIGen fallback is needed).")

    manifest = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "results": {},
    }

    manifest["results"]["apigen"] = download_apigen(args.out_dir, token, args.force)
    manifest["results"]["openmathreasoning_tir"] = download_openmathreasoning_tir(
        args.out_dir, token, args.openmathreasoning_limit, args.force
    )
    manifest["results"]["openhermes"] = download_openhermes(args.out_dir, token, args.force)

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"Manifest written -> {manifest_path}")

    failed = [k for k, v in manifest["results"].items() if v["status"] not in ("ok", "skipped_existing")]
    if failed:
        logger.warning(f"Datasets with issues: {failed}. Check manifest.json for details.")
    else:
        logger.info("All datasets downloaded successfully.")


if __name__ == "__main__":
    main()