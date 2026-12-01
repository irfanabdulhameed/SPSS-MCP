"""Data changes. Each one reads a file and writes a NEW file in the output folder.

Input files are never modified. There is no free-form expression language:
every change is a fixed, structured operation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyreadstat

from . import fmt
from .config import Settings
from .data import Dataset, pick
from .safety import SafetyError, check_variable_name, clean_text, output_path, publish_new_file, temp_path_for

_CSV_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def _csv_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Stop spreadsheet apps from running text cells as formulas (CSV injection)."""
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object or pd.api.types.is_string_dtype(out[c]):
            out[c] = out[c].map(lambda v: "'" + v if isinstance(v, str) and v.startswith(_CSV_FORMULA_START) else v)
    out.columns = ["'" + c if c.startswith(_CSV_FORMULA_START) else c for c in out.columns]
    return out


def _new_name(ds: Dataset, name: str) -> str:
    name = check_variable_name(name)
    if name.lower() in {c.lower() for c in ds.df.columns}:
        raise SafetyError(f"A variable named '{name}' already exists. Pick a new name.")
    return name


def _write(ds: Dataset, df: pd.DataFrame, labels: dict, value_labels: dict, measure: dict,
           filename: str, s: Settings) -> str:
    final = output_path(filename, s)
    tmp = temp_path_for(final)
    try:
        if final.suffix.lower() == ".csv":
            _csv_safe(df).to_csv(tmp, index=False)
        else:
            cols = list(df.columns)
            pyreadstat.write_sav(
                df, str(tmp),
                column_labels=[labels.get(c) or None for c in cols],
                variable_value_labels={k: v for k, v in value_labels.items() if k in cols and v},
                variable_measure={k: v for k, v in measure.items() if k in cols and v in ("nominal", "ordinal", "scale")},
            )
        publish_new_file(tmp, final)
    except SafetyError:
        raise
    except Exception as exc:
        raise SafetyError(f"Could not write the file ({type(exc).__name__}).") from None
    finally:
        tmp.unlink(missing_ok=True)
    return final.name


def compute_scale_score(ds: Dataset, items, new_variable: str, method: str, min_valid: int | None,
                        label: str | None, output_file: str, s: Settings) -> str:
    cols = pick(ds, items, s, numeric=True, minimum=2)
    name = _new_name(ds, new_variable)
    need = len(cols) if min_valid is None else int(min_valid)
    if not 1 <= need <= len(cols):
        raise SafetyError(f"min_valid must be between 1 and {len(cols)}.")
    block = ds.df[cols]
    valid = block.notna().sum(axis=1)
    score = block.mean(axis=1) if method == "mean" else block.sum(axis=1, min_count=1)
    score = score.where(valid >= need, np.nan)
    df = ds.df.copy()
    df[name] = score
    labels = dict(ds.var_labels)
    labels[name] = clean_text(label, 120) if label else f"{method.title()} of {', '.join(cols)}"[:120]
    measure = dict(ds.measure)
    measure[name] = "scale"
    out = _write(ds, df, labels, ds.value_labels, measure, output_file, s)
    fn = "MEAN" if method == "mean" else "SUM"
    return fmt.finish([
        f"## Scale score created\nNew file: `{out}` in the output folder (the original is unchanged).",
        fmt.table(["New variable", "Method", "Items", "Cases scored", "Mean", "Std. Deviation"],
                  [[name, method, len(cols), int(score.notna().sum()), fmt.num(score.mean(), 4), fmt.num(score.std(ddof=1), 5)]]),
        f"A case is scored only when at least {need} of {len(cols)} items are answered.",
        "User-defined missing codes are saved as system-missing in the new file.",
        fmt.syntax(f"COMPUTE {name} = {fn}.{need}({', '.join(cols)}).", "EXECUTE.", names=[name, *cols]),
    ], s.max_output_chars)


def reverse_code(ds: Dataset, variables, scale_min: float, scale_max: float, suffix: str,
                 output_file: str, s: Settings) -> str:
    cols = pick(ds, variables, s, numeric=True)
    if scale_max <= scale_min:
        raise SafetyError("scale_max must be greater than scale_min.")
    df = ds.df.copy()
    labels, vlabels, measure = dict(ds.var_labels), dict(ds.value_labels), dict(ds.measure)
    rows, made = [], []
    for c in cols:
        name = _new_name(ds, f"{c}{suffix}")
        x = df[c]
        bad = int(((x < scale_min) | (x > scale_max)).sum())
        df[name] = scale_min + scale_max - x
        labels[name] = clean_text(f"{ds.label(c) or c} (reversed)", 120)
        if ds.value_labels.get(c):
            vlabels[name] = {scale_min + scale_max - float(k): v for k, v in ds.value_labels[c].items() if _isnum(k)}
        measure[name] = measure.get(c, "ordinal")
        made.append(name)
        rows.append([c, name, bad])
    out = _write(ds, df, labels, vlabels, measure, output_file, s)
    parts = [
        f"## Reverse-coded\nNew file: `{out}` in the output folder (the original is unchanged).",
        fmt.table(["Original", "Reversed", "Values outside the scale range"], rows),
        f"Formula: new = {scale_min:g} + {scale_max:g} − old.",
    ]
    if any(r[2] for r in rows):
        parts.append("**Warning:** some values fall outside the scale range you gave; check the min and max.")
    parts.append(fmt.syntax(*[f"COMPUTE {n} = {scale_min + scale_max:g} - {c}." for c, n in zip(cols, made)], "EXECUTE.", names=[*cols, *made]))
    return fmt.finish(parts, s.max_output_chars)


def _isnum(x) -> bool:
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def recode_values(ds: Dataset, variable: str, mapping, new_variable: str, unmapped: str,
                  output_file: str, s: Settings) -> str:
    src = pick(ds, [variable], s)[0]
    name = _new_name(ds, new_variable)
    if not mapping or len(mapping) > 500:
        raise SafetyError("Give between 1 and 500 mappings.")
    numeric_src = pd.api.types.is_numeric_dtype(ds.df[src])
    lookup = {}
    new_vals = []
    for item in mapping:
        if not isinstance(item, dict) or "from" not in item or "to" not in item:
            raise SafetyError("Each mapping needs 'from' and 'to', such as {'from': 1, 'to': 0}.")
        old, new = item["from"], item["to"]
        if numeric_src:
            if not _isnum(old):
                raise SafetyError(f"'{variable}' is numeric, so 'from' values must be numbers.")
            old = float(old)
        if new is not None and not _isnum(new):
            raise SafetyError("'to' values must be numbers (or null for missing).")
        lookup[old] = None if new is None else float(new)
        new_vals.append(new)
    x = ds.df[src]
    mapped = x.map(lambda v: lookup.get(float(v) if numeric_src and pd.notna(v) else v, "__keep__"))
    if unmapped == "keep":
        if not numeric_src:
            raise SafetyError("unmapped='keep' only works for numeric variables; use 'missing'.")
        result = np.where(mapped == "__keep__", x, mapped)
    else:
        result = np.where(mapped == "__keep__", np.nan, mapped)
    result = pd.to_numeric(pd.Series(result, index=x.index), errors="coerce")
    df = ds.df.copy()
    df[name] = result
    labels = dict(ds.var_labels)
    labels[name] = clean_text(f"Recode of {ds.label(src) or src}", 120)
    out = _write(ds, df, labels, ds.value_labels, dict(ds.measure), output_file, s)
    counts = result.value_counts(dropna=False).sort_index()
    return fmt.finish([
        f"## Recoded\nNew file: `{out}` in the output folder (the original is unchanged).",
        fmt.table(["New value", "Count"], [["missing" if pd.isna(k) else fmt.num(k, 2), int(v)] for k, v in counts.items()]),
        f"Values not listed were {'kept as they were' if unmapped == 'keep' else 'set to missing'}.",
    ], s.max_output_chars)
