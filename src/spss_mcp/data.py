"""Loading data files and their SPSS dictionary (labels, value labels, measure levels)."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pyreadstat

from .config import Settings
from .safety import SafetyError, clean_text, resolve_input_file


@dataclass
class Dataset:
    path: Path
    df: pd.DataFrame
    var_labels: dict[str, str] = field(default_factory=dict)
    value_labels: dict[str, dict] = field(default_factory=dict)
    measure: dict[str, str] = field(default_factory=dict)
    user_missing: dict[str, list] = field(default_factory=dict)
    file_label: str = ""
    renamed: frozenset = frozenset()  # column names changed by cleaning (not the names in the file)

    def label(self, var: str) -> str:
        return self.var_labels.get(var) or ""

    def value_label(self, var: str, value) -> str:
        labels = self.value_labels.get(var) or {}
        if value in labels:
            return str(labels[value])
        try:
            f = float(value)
            for k, v in labels.items():
                try:
                    if float(k) == f:
                        return str(v)
                except (TypeError, ValueError):
                    continue
        except (TypeError, ValueError):
            pass
        return ""


_MAX_CELLS = 50_000_000  # rows x columns; stops compressed files from expanding without limit

_CACHE: "OrderedDict[tuple, Dataset]" = OrderedDict()
_CACHE_LOCK = threading.Lock()
_CACHE_SIZE = 4


def _clean_columns(ds: Dataset) -> Dataset:
    """Column names are untrusted text: clean, shorten and de-duplicate them once, here."""
    mapping, seen = {}, set()
    for c in ds.df.columns:
        new = clean_text(c, 64) or "unnamed"
        base, i = new, 2
        while new.lower() in seen:
            new = f"{base[:58]}_{i}"
            i += 1
        seen.add(new.lower())
        mapping[c] = new
    if any(k != v for k, v in mapping.items()):
        ds.df = ds.df.rename(columns=mapping)
        ds.renamed = frozenset(v for k, v in mapping.items() if k != v)
        for attr in ("var_labels", "value_labels", "measure", "user_missing"):
            d = getattr(ds, attr)
            setattr(ds, attr, {mapping.get(k, k): v for k, v in d.items()})
    return ds


def _read(path: Path) -> Dataset:
    return _clean_columns(_read_raw(path))


def _read_raw(path: Path) -> Dataset:
    ext = path.suffix.lower()
    if ext in (".csv", ".tsv"):
        df = pd.read_csv(
            path,
            sep="\t" if ext == ".tsv" else ",",
            encoding_errors="replace",
            low_memory=False,
        )
        df.columns = [str(c) for c in df.columns]
        return Dataset(path=path, df=df)

    meta_reader = pyreadstat.read_por if ext == ".por" else pyreadstat.read_sav
    _, head = meta_reader(str(path), metadataonly=True)
    rows, cols = head.number_rows, head.number_columns
    if rows is not None and cols and rows * cols > _MAX_CELLS:
        raise SafetyError(
            f"'{path.name}' has {rows:,} cases x {cols:,} variables, more than this server "
            f"handles ({_MAX_CELLS:,} values). Split the file or keep fewer variables."
        )
    if ext == ".por":
        # .por has no user_missing option; pyreadstat already returns missing codes as NaN.
        df, meta = pyreadstat.read_por(str(path), apply_value_formats=False)
    else:
        # user_missing=False: SPSS user-defined missing codes become NaN, as SPSS treats them.
        df, meta = pyreadstat.read_sav(str(path), user_missing=False, apply_value_formats=False)
    vl = {}
    for var, labelset in (meta.variable_to_label or {}).items():
        vl[var] = dict((meta.value_labels or {}).get(labelset, {}))
    return Dataset(
        path=path,
        df=df,
        var_labels={k: v for k, v in zip(meta.column_names, meta.column_labels or []) if v},
        value_labels=vl,
        measure=dict(getattr(meta, "variable_measure", {}) or {}),
        user_missing={
            **{k: list(v) for k, v in (getattr(meta, "missing_user_values", {}) or {}).items()},
        },
        file_label=getattr(meta, "file_label", "") or "",
    )


def load(raw_path: str, settings: Settings) -> Dataset:
    path = resolve_input_file(raw_path, settings)
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    with _CACHE_LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    try:
        ds = _read(path)
    except SafetyError:
        raise
    except Exception as exc:  # parser errors: report type only, no internals
        raise SafetyError(
            f"Could not read '{path.name}' ({type(exc).__name__}). "
            "Check that it is a valid data file."
        ) from None
    with _CACHE_LOCK:
        _CACHE[key] = ds
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
    return ds


def pick(ds: Dataset, names, settings: Settings, *, numeric: bool = False,
         minimum: int = 1) -> list[str]:
    """Match requested variable names to real columns (exact, then case-insensitive)."""
    if isinstance(names, str):
        names = [names]
    names = list(names or [])
    if len(names) < minimum:
        raise SafetyError(f"Give at least {minimum} variable(s).")
    if len(names) > settings.max_variables:
        raise SafetyError(f"At most {settings.max_variables} variables per call.")
    cols = list(ds.df.columns)
    lower = {}
    for c in cols:
        lower.setdefault(c.lower(), []).append(c)
    out: list[str] = []
    for n in names:
        if not isinstance(n, str):
            raise SafetyError("Variable names must be text.")
        n = n.strip()
        if n in cols:
            match = n
        elif len(lower.get(n.lower(), [])) == 1:
            match = lower[n.lower()][0]
        else:
            raise SafetyError(
                f"No variable named '{n[:64]}'. Use describe_dataset to list variables."
            )
        if numeric and not pd.api.types.is_numeric_dtype(ds.df[match]):
            raise SafetyError(f"'{match}' is not numeric, so it can't be used here.")
        if match not in out:
            out.append(match)
    return out
