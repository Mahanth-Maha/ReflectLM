import argparse
import json

from harness.papers import PaperStore
from harness.runner import compare_runs


def main():
    ap = argparse.ArgumentParser(prog="researchreflect")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_lib = sub.add_parser("library")
    p_lib.add_argument("--store", default="data/papers")
    p_lib.add_argument("--filter", default="")

    p_open = sub.add_parser("open")
    p_open.add_argument("paper_ref")
    p_open.add_argument("--store", default="data/papers")

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("reports", nargs="+")

    args = ap.parse_args()
    if args.cmd == "library":
        store = PaperStore(args.store)
        print(json.dumps(store.list_library(args.filter), indent=2))
    elif args.cmd == "open":
        store = PaperStore(args.store)
        print(json.dumps(store.open_paper(args.paper_ref), indent=2))
    elif args.cmd == "compare":
        print(compare_runs(args.reports))


if __name__ == "__main__":
    main()
