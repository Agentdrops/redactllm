"""Command line: try redaction on text or files.

echo "call me on 98450 12345" | redactllm
redactllm notes.txt --json
redactllm notes.txt --policy EMAIL=hash --policy IP_ADDRESS=allow
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from .core.redactor import Redactor
from .exceptions import ConfigError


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

    policy = {}
    for item in args.policy:
        label, sep, action = item.partition("=")
        if not sep or not label.strip() or not action.strip():
            p.error(f"--policy expects LABEL=ACTION, got {item!r}")
        policy[label.strip()] = action.strip()

    try:
        redactor = Redactor(policy=policy)
    except ConfigError as exc:
        p.error(str(exc))

    if args.file == "-":
        text = sys.stdin.read()
    else:
        try:
            text = Path(args.file).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            p.exit(2, f"redactllm: cannot read {args.file}: {exc}\n")

    result = redactor.redact(text)

    if args.json:
        print(  # noqa: T201 - CLI output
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
            print(f"\nredacted {len(result.entities)} item(s) ({summary})", file=sys.stderr)  # noqa: T201
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
