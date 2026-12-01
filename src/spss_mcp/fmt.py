"""Small helpers that turn numbers into SPSS-style Markdown tables."""

from __future__ import annotations

import math
import re

from .data import Dataset
from .safety import clean_text

_SYNTAX_SAFE = re.compile(r"^[A-Za-z@#$][A-Za-z0-9_.@#$]{0,63}$")


def num(x, d: int = 3) -> str:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return clean_text(x, 40)
    if math.isnan(f):
        return ""
    if math.isinf(f):
        return "∞" if f > 0 else "-∞"
    return f"{f:.{d}f}"


def pval(p) -> str:
    try:
        f = float(p)
    except (TypeError, ValueError):
        return ""
    if math.isnan(f):
        return ""
    return "< .001" if f < 0.001 else f"{f:.3f}".replace("0.", ".", 1)


def table(headers: list[str], rows: list[list]) -> str:
    head = "| " + " | ".join(headers) + " |"
    sep = "|" + "|".join("---" for _ in headers) + "|"
    body = ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def var(ds: Dataset, name: str) -> str:
    """Variable name plus its label, cleaned for display."""
    label = ds.label(name)
    shown = clean_text(name, 64)
    return f"{shown} ({clean_text(label, 80)})" if label else shown


def vlabel(ds: Dataset, name: str, value) -> str:
    lab = ds.value_label(name, value)
    shown = num(value, 2) if isinstance(value, float) and not float(value).is_integer() else (
        str(int(value)) if isinstance(value, float) else clean_text(value, 60)
    )
    return f"{shown} = {clean_text(lab, 60)}" if lab else shown


def header(title: str, ds: Dataset) -> str:
    return f"## {title}\nFile: `{clean_text(ds.path.name, 100)}`"


def syntax(*lines: str, names: list[str] | None = None) -> str:
    """An equivalent SPSS syntax block, only shown when every name is a plain SPSS name."""
    if names and not all(_SYNTAX_SAFE.fullmatch(n) for n in names):
        return ""
    return "Equivalent SPSS syntax (to reproduce in SPSS):\n```\n" + "\n".join(lines) + "\n```"


def finish(parts: list[str], limit: int) -> str:
    text = "\n\n".join(p for p in parts if p)
    if len(text) > limit:
        text = text[: limit - 80] + "\n\n…output shortened. Ask for fewer variables."
    return text
