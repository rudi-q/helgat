"""Command line: speech2gat2 clip.wav [--start S] [--end S] [--json PATH] [--explain]"""

from __future__ import annotations

import argparse
import sys

from .api import transcribe


def main(argv: list[str] | None = None) -> None:
    try:  # so ↑ ↓ print on Windows consoles
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(prog="speech2gat2",
                                 description="Draft basic-level GAT 2 transcript of English speech (experimental).")
    ap.add_argument("audio", help="audio file (wav, mp3, m4a, …)")
    ap.add_argument("--start", type=float, help="start of the window to transcribe, in seconds")
    ap.add_argument("--end", type=float, help="end of the window to transcribe, in seconds")
    ap.add_argument("--json", metavar="PATH", help="also save the full result as JSON")
    ap.add_argument("--explain", action="store_true", help="print the measurement behind every symbol")
    args = ap.parse_args(argv)

    try:
        t = transcribe(args.audio, start=args.start, end=args.end)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"speech2gat2: error: {e}", file=sys.stderr)
        raise SystemExit(2) from None
    if args.explain:
        t.explain()
    else:
        print(t.text)
    if args.json:
        t.to_json(args.json)


if __name__ == "__main__":
    main()
