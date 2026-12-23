"""Write the README tables from the JSON files in results/.

No number in the README tables is typed by hand. With --check the script changes
nothing and fails if the README does not match the files, which is what CI runs.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
RESULTS = ROOT / "results"
PENDING = "*Not measured yet.*"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    # An empty cell gets a single space, the same padding as every other cell.
    return "\n".join("|" + "|".join(f" {c} " if c else " " for c in line) + "|" for line in lines)


def compare(rows: list[dict[str, Any]]) -> str:
    header = ["Weights", "Perplexity", "Decode tok/s (IQR)", "Weights on GPU", "Peak", "On disk"]
    body = []
    for row in rows:
        speed = row["decode_tokens_per_s"]
        sizes = [row["weights_bytes"], row["decode_peak_bytes"], row["disk_bytes"]]
        body.append(
            [
                row["variant"],
                f"{row['perplexity']:.3f}",
                f"{speed['median']:.1f} ({speed['iqr']:.1f})",
                *(f"{size / 1e6:.0f} MB" for size in sizes),
            ]
        )
    return table(header, body)


def sensitivity(rows: list[dict[str, Any]]) -> str:
    base, *groups = rows
    groups.sort(key=lambda row: row["delta"], reverse=True)
    body = [["none, all bf16", "0", f"{base['perplexity']:.3f}", "", ""]]
    body += [
        [
            f"`{row['group']}`",
            f"{row['parameters'] / 1e6:.1f}M",
            f"{row['perplexity']:.3f}",
            f"{row['delta']:+.3f}",
            f"{row['delta'] / row['parameters'] * 1e8:+.3f}",
        ]
        for row in groups
    ]
    header = ["Only this layer in int4", "Parameters", "Perplexity", "Change", "Per 100M params"]
    return table(header, body)


def batch(rows: list[dict[str, Any]]) -> str:
    sizes = sorted({row["batch"] for row in rows})
    speeds = {(r["variant"], r["batch"]): r["decode_tokens_per_s"] for r in rows}
    variants = list(dict.fromkeys(row["variant"] for row in rows))
    body = [
        [v, *(f"{speeds[v, s]['median']:.0f} ({speeds[v, s]['iqr']:.0f})" for s in sizes)]
        for v in variants
    ]
    return table(["Decode tok/s (IQR)", *(f"batch {size}" for size in sizes)], body)


def profile(rows: list[dict[str, Any]]) -> str:
    body = []
    for row in rows:
        step = 1e3 / row["decode_tokens_per_s"]["median"]
        busy = row["gpu_busy_ms_per_step"]
        body.append(
            [
                row["variant"],
                f"{step:.1f} ms",
                f"{busy:.1f} ms",
                f"{step - busy:.1f} ms",
                f"{row['kernels_per_step']:.0f}",
            ]
        )
    header = ["Weights", "Time per step", "GPU busy", "GPU idle", "Kernels per step"]
    return table(header, body)


RENDERERS = {"compare": compare, "batch": batch, "sensitivity": sensitivity, "profile": profile}


def main() -> int:
    old = new = README.read_text(encoding="utf-8")
    for name, render in RENDERERS.items():
        path = RESULTS / f"{name}.json"
        text = render(json.loads(path.read_text())["rows"]) if path.exists() else PENDING
        block = f"<!-- {name} -->\n{text}\n<!-- /{name} -->"
        new, found = re.subn(
            rf"<!-- {name} -->.*?<!-- /{name} -->", lambda _, b=block: b, new, flags=re.S
        )
        if found != 1:
            sys.exit(f"README.md needs exactly one {name} block, found {found}")
    if "--check" in sys.argv[1:]:
        if new != old:
            print("README tables do not match results/. Run python scripts/render_tables.py")
        return int(new != old)
    README.write_text(new, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
