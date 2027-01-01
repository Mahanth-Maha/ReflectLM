""" Phase_01_FineTune_07_BFCL_BenchMark_01_Download.py
Usage:
python Phase_01_FineTune_07_BFCL_BenchMark_01_Download.py --out_dir data/bench/bfcl
"""
import argparse
import json
import os

from huggingface_hub import hf_hub_download, list_repo_files

REPO_ID = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"

# Preferred categories, in priority order. All are single-turn, non-executable
# (so no sandboxed code execution needed), and have "possible_answer" ground
# truth files for AST/argument-match scoring.
PREFERRED_CATEGORIES = [
    "BFCL_v3_simple",
    "BFCL_v3_multiple",
    "BFCL_v3_parallel",
    "BFCL_v3_parallel_multiple",
    "BFCL_v3_irrelevance",
    "BFCL_v3_live_simple",
    "BFCL_v3_live_multiple",
    "BFCL_v3_live_parallel",
    "BFCL_v3_live_parallel_multiple",
    "BFCL_v3_live_irrelevance",
    "BFCL_v3_live_relevance",
]


def resolve_available_categories(all_files, preferred):
    file_stems = {os.path.splitext(f)[0] for f in all_files if f.endswith(".json")}
    resolved = [c for c in preferred if c in file_stems]
    missing = [c for c in preferred if c not in file_stems]
    return resolved, missing


def find_answer_path(all_files, category):
    """possible_answer files may live at 'possible_answer/<cat>.json' or
    flat at '<cat>.json' inside a different naming scheme; check both."""
    candidates = [
        f"possible_answer/{category}.json",
        f"{category}_answer.json",
    ]
    for c in candidates:
        if c in all_files:
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/bench/bfcl")
    ap.add_argument("--categories", nargs="+", default=None,
                     help="Override the auto-detected category list.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Listing files in {REPO_ID} ...")
    all_files = list_repo_files(REPO_ID, repo_type="dataset")
    print(f"  {len(all_files)} total files in repo")

    if args.categories:
        categories, missing = args.categories, []
    else:
        categories, missing = resolve_available_categories(all_files, PREFERRED_CATEGORIES)

    print(f"\nResolved categories to download: {categories}")
    if missing:
        print(f"  [!] Not found in repo, skipped: {missing}")

    manifest = {"repo_id": REPO_ID, "categories": {}}

    for cat in categories:
        print(f"\nDownloading category: {cat}")
        data_file = f"{cat}.json"
        if data_file not in all_files:
            print(f"  [!] {data_file} not in repo file list, skipping.")
            manifest["categories"][cat] = {"error": "data file not found in repo"}
            continue

        local_data = hf_hub_download(repo_id=REPO_ID, filename=data_file,
                                      repo_type="dataset", local_dir=args.out_dir)

        answer_rel_path = find_answer_path(all_files, cat)
        local_answer = None
        if answer_rel_path:
            local_answer = hf_hub_download(repo_id=REPO_ID, filename=answer_rel_path,
                                            repo_type="dataset", local_dir=args.out_dir)
        else:
            print(f"  [!] No ground-truth answer file found for {cat} "
                  f"(checked possible_answer/{cat}.json and {cat}_answer.json)")

        with open(local_data) as f:
            n_questions = sum(1 for line in f if line.strip())
        n_answers = None
        if local_answer:
            with open(local_answer) as f:
                n_answers = sum(1 for line in f if line.strip())

        manifest["categories"][cat] = {
            "data_path": local_data,
            "answer_path": local_answer,
            "n_questions": n_questions,
            "n_answers": n_answers,
        }
        print(f"  {n_questions} questions, {n_answers} ground-truth answers")

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest written -> {manifest_path}")

    # Also dump the full repo file listing for reference/debugging
    with open(os.path.join(args.out_dir, "_repo_file_listing.txt"), "w") as f:
        f.write("\n".join(sorted(all_files)))
    print(f"Full repo file listing saved -> {os.path.join(args.out_dir, '_repo_file_listing.txt')}")


if __name__ == "__main__":
    main()