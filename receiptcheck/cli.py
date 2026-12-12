"""Command line: receiptcheck path/to/trace.json [more.json ...] [--json] [--llm]"""
from __future__ import annotations

import argparse
import json
import sys

from .check import check_file


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="receiptcheck",
        description="Flag agent claims that their own tool results contradict.")
    p.add_argument("traces", nargs="+", help="trajectory JSON files (OpenAI messages, smolagents or native)")
    p.add_argument("--json", action="store_true", help="print machine-readable results")
    p.add_argument("--llm", action="store_true", help="second pass with an LLM judge when rules find nothing")
    p.add_argument("--model", default=None, help="model for --llm (OpenRouter id)")
    args = p.parse_args(argv)

    any_flag = False
    results = {}
    for path in args.traces:
        try:
            rep = check_file(path, llm=args.llm, model=args.model)
        except (ValueError, json.JSONDecodeError, OSError) as e:
            print(f"{path}: could not read trace ({e})", file=sys.stderr)
            return 2
        any_flag |= rep.flagged
        if args.json:
            results[path] = rep.to_dict()
        else:
            print(f"== {path}\n{rep.summary()}\n")
    if args.json:
        print(json.dumps(results, indent=2))
    return 1 if any_flag else 0


if __name__ == "__main__":
    sys.exit(main())
