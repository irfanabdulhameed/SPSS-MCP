"""Case selection (the SPSS FILTER BY step) from structured conditions.

A filter is data, never an expression:

    {"all": [{"var": "consent", "op": "eq", "value": "Yes"},
             {"any": [{"var": "age", "op": "ge", "value": 18},
                      {"var": "role", "op": "in", "values": [1, 2]}]}]}

Operators: eq, ne, gt, ge, lt, le, in, not_in, missing, not_missing.
A condition on a missing value excludes the case (as SPSS FILTER BY does),
except for the missing / not_missing operators.

Straight-liners: cases whose chosen items all have the same answer
(standard deviation 0) can be excluded on top of the filter.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd

from . import fmt
from .config import Settings
from .data import Dataset, pick
from .safety import SafetyError, clean_text
from .spss_syntax import name as sx_name, number as sx_number, string as sx_string

OPS = {"eq": "=", "ne": "~=", "gt": ">", "ge": ">=", "lt": "<", "le": "<="}
ALL_OPS = set(OPS) | {"in", "not_in", "missing", "not_missing"}
FILTER_VAR = "mcp_filter"
STRAIGHT_VAR = "mcp_sd"
MAX_CONDITIONS = 50
MAX_DEPTH = 4


class _Built:
    def __init__(self) -> None:
        self.count = 0
        self.notes: list[str] = []
        self.spss_ok = True


def _value_for(ds: Dataset, var: str, raw, built: _Built):
    """Turn a filter value into what the column holds. Labels map to codes."""
    col = ds.df[var]
    if pd.api.types.is_numeric_dtype(col):
        if isinstance(raw, bool):
            raise SafetyError("Filter values must be numbers or text, not true/false.")
        if isinstance(raw, (int, float)):
            if not math.isfinite(float(raw)):
                raise SafetyError("Filter values must be finite numbers.")
            return float(raw)
        if isinstance(raw, str):
            try:
                return float(raw.strip())
            except ValueError:
                pass
            hits = [k for k, v in (ds.value_labels.get(var) or {}).items()
                    if str(v).strip().lower() == raw.strip().lower()]
            if len(hits) == 1:
                built.notes.append(f"'{clean_text(raw, 40)}' in {clean_text(var, 64)} matched value label code {fmt.num(hits[0], 0) if float(hits[0]).is_integer() else hits[0]}.")
                return float(hits[0])
            raise SafetyError(
                f"'{clean_text(raw, 40)}' is not a number or a value label of '{clean_text(var, 64)}'. "
                "Use describe_dataset to see its codes and labels."
            )
        raise SafetyError("Filter values must be numbers or text.")
    if not isinstance(raw, (str, int, float)) or isinstance(raw, bool):
        raise SafetyError("Filter values must be numbers or text.")
    return str(raw)


def _cond(ds: Dataset, node: dict, s: Settings, built: _Built, depth: int) -> tuple[pd.Series, str]:
    if not isinstance(node, dict):
        raise SafetyError("Each filter condition must be an object such as {'var': 'x', 'op': 'eq', 'value': 1}.")
    if depth > MAX_DEPTH:
        raise SafetyError(f"Filters can nest at most {MAX_DEPTH} levels.")
    groups = [k for k in ("all", "any") if k in node]
    if groups:
        if len(groups) > 1 or len(node) != 1:
            raise SafetyError("A group must have exactly one key: 'all' or 'any'.")
        kind = groups[0]
        items = node[kind]
        if not isinstance(items, list) or not items:
            raise SafetyError(f"'{kind}' needs a non-empty list of conditions.")
        parts = [_cond(ds, it, s, built, depth + 1) for it in items]
        masks = [m for m, _ in parts]
        mask = masks[0].copy()
        for m in masks[1:]:
            mask = (mask & m) if kind == "all" else (mask | m)
        joiner = " AND " if kind == "all" else " OR "
        return mask, "(" + joiner.join(x for _, x in parts) + ")"

    built.count += 1
    if built.count > MAX_CONDITIONS:
        raise SafetyError(f"At most {MAX_CONDITIONS} filter conditions.")
    allowed = {"var", "op", "value", "values"}
    if set(node) - allowed or "var" not in node or "op" not in node:
        raise SafetyError("A condition needs 'var' and 'op', plus 'value' or 'values'.")
    var = pick(ds, [node["var"]], s)[0]
    op = node["op"]
    if op not in ALL_OPS:
        raise SafetyError(f"Unknown filter operator. Use one of: {', '.join(sorted(ALL_OPS))}.")
    col = ds.df[var]
    present = col.notna()
    try:
        spss_var = sx_name(var)
    except SafetyError:
        built.spss_ok = False
        spss_var = var

    def lit(v) -> str:
        if not built.spss_ok:
            return ""
        return sx_number(v) if isinstance(v, float) else sx_string(v)

    if op == "missing":
        return ~present, f"MISSING({spss_var})"
    if op == "not_missing":
        return present, f"NOT MISSING({spss_var})"
    if op in ("in", "not_in"):
        values = node.get("values")
        if not isinstance(values, list) or not 1 <= len(values) <= 200:
            raise SafetyError(f"'{op}' needs 'values': a list of 1 to 200 values.")
        vals = [_value_for(ds, var, v, built) for v in values]
        hit = col.isin(vals) if pd.api.types.is_numeric_dtype(col) else col.astype(str).str.rstrip().isin([str(v).rstrip() for v in vals])
        syntax = f"ANY({spss_var}, {', '.join(lit(v) for v in vals)})"
        if op == "in":
            return hit & present, syntax
        return (~hit) & present, f"NOT {syntax}"
    if "value" not in node:
        raise SafetyError(f"'{op}' needs a 'value'.")
    v = _value_for(ds, var, node["value"], built)
    if op in ("gt", "ge", "lt", "le") and not isinstance(v, float):
        raise SafetyError(f"'{op}' only works on numeric variables.")
    if isinstance(v, float):
        x = col.astype(float)
        result = {"eq": x == v, "ne": x != v, "gt": x > v, "ge": x >= v, "lt": x < v, "le": x <= v}[op]
    else:
        x = col.astype(str).str.rstrip()
        result = (x == v.rstrip()) if op == "eq" else (x != v.rstrip())
    return result & present, f"{spss_var} {OPS[op]} {lit(v)}"


def apply(ds: Dataset, filter_spec: dict | None, straightline_items: list[str] | None,
          s: Settings) -> tuple[Dataset, str, list[str]]:
    """Return (filtered dataset, Markdown summary, SPSS syntax lines for the same selection)."""
    if not filter_spec and not straightline_items:
        return ds, "", []
    n0 = len(ds.df)
    built = _Built()
    keep = pd.Series(True, index=ds.df.index)
    rows = [["Cases in file", n0]]
    syntax: list[str] = []
    expr_parts: list[str] = []
    if filter_spec:
        mask, expr = _cond(ds, filter_spec, s, built, 1)
        keep &= mask.fillna(False).astype(bool)
        rows.append(["After filter", int(keep.sum())])
        expr_parts.append(expr)
    if straightline_items:
        items = pick(ds, straightline_items, s, numeric=True, minimum=2)
        sd = ds.df[items].std(axis=1, ddof=1)
        # Cases with fewer than 2 answers have no SD and are kept, as in the syntax below.
        straight = sd.fillna(np.inf) == 0
        dropped = int((keep & straight).sum())
        keep &= ~straight
        rows.append([f"After excluding straight-liners on {len(items)} items ({dropped} removed)", int(keep.sum())])
        try:
            names = [sx_name(i) for i in items]
            syntax.append(f"COMPUTE {STRAIGHT_VAR} = SD({', '.join(names)}).")
            expr_parts.append(f"(MISSING({STRAIGHT_VAR}) OR {STRAIGHT_VAR} > 0)")
        except SafetyError:
            built.spss_ok = False
    if keep.sum() == 0:
        raise SafetyError("No cases are left after filtering. Check the filter values.")
    if built.spss_ok:
        syntax += [f"COMPUTE {FILTER_VAR} = {' AND '.join(expr_parts)}.", f"FILTER BY {FILTER_VAR}.", "EXECUTE."]
    else:
        syntax = []
    out = replace(ds, df=ds.df.loc[keep])
    parts = ["### Case selection", fmt.table(["Step", "Cases"], rows)]
    parts += built.notes
    if syntax:
        parts.append("Selection syntax:\n```\n" + "\n".join(syntax) + "\n```")
    return out, "\n\n".join(parts), syntax
