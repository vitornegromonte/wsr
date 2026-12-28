"""Writing an experiment's results: a JSON payload and a Markdown table next to it."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path


def md_row(*cells: str) -> str:
    return "| " + " | ".join(cells) + " |"


def md_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """A Markdown table as a list of lines."""
    return [md_row(*header), md_row(*["---"] * len(header)), *(md_row(*r) for r in rows)]


def fmt_points(d: dict | None) -> str:
    """``{"mean", "low", "high"}`` in points as ``+0.26 [+0.21, +0.32]``; empty for ``None``."""
    return f"{d['mean']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}]" if d else ""


def write_report(out: Path, tag: str, payload: dict, lines: Sequence[str]) -> tuple[Path, Path]:
    """Write ``out/tag.json`` and ``out/tag.md``; create ``out`` if needed."""
    out.mkdir(parents=True, exist_ok=True)
    js, md = out / f"{tag}.json", out / f"{tag}.md"
    js.write_text(json.dumps(payload, indent=2))
    md.write_text("\n".join(lines) + "\n")
    return js, md
