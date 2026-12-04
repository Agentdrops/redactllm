"""Command line: try redaction on text or files.

echo "call me on 98450 12345" | redactllm
redactllm notes.txt --json
redactllm notes.txt --policy EMAIL=hash --policy IP_ADDRESS=allow
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from . import __version__
from .core.redactor import Redactor


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="redactllm", description="Redact personal data from text (no models, runs locally)."
    )
    p.add_argument("file", nargs="?", default="-", help="file to read, or - for stdin (default)")
    p.add_argument("--json", action="store_true", help="print entities as JSON instead of text")
    p.add_argument(
        "--policy",
        action="append",
        default=[],
        metavar="LABEL=ACTION",
        help="mask (default), hash, drop or allow; repeatable",
    )
    p.add_argument("--version", action="version", version=f"redactllm {__version__}")
    args = p.parse_args(argv)

    text = sys.stdin.read() if args.file == "-" else open(args.file, encoding="utf-8").read()
    policy = dict(item.split("=", 1) for item in args.policy)
    result = Redactor(policy=policy).redact(text)

    if args.json:
        print(
            json.dumps(
                {
                    "text": result.text,
                    "counts": result.counts,
                    "entities": [
                        {
                            "label": e.label,
                            "start": e.start,
                            "end": e.end,
                            "action": e.action,
                            "replacement": e.replacement,
                            "score": round(e.score, 2),
                        }
                        for e in result.entities
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        sys.stdout.write(result.text)
        if result.text and not result.text.endswith("\n"):
            sys.stdout.write("\n")
        if result.entities:
            summary = ", ".join(f"{k}: {v}" for k, v in result.counts.items())
            print(f"\nredacted {len(result.entities)} item(s) ({summary})", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
