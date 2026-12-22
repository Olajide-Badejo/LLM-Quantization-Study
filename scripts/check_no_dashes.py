"""Fail if a tracked text file contains an em dash, en dash or a lookalike."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BANNED = "\u2012\u2013\u2014\u2015\u2e3a\u2e3b"


def main() -> int:
    tracked = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split("\0")
    hits = 0
    for name in filter(None, tracked):
        for number, line in enumerate((ROOT / name).read_text(encoding="utf-8").splitlines(), 1):
            if any(char in line for char in BANNED):
                print(f"{name}:{number}: {line.strip()}")
                hits += 1
    return int(hits > 0)


if __name__ == "__main__":
    sys.exit(main())
