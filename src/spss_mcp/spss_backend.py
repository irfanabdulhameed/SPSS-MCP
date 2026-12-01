"""Runs procedures in IBM SPSS Statistics through SPSS's own Python.

Flow for one tool call:
1. spss_syntax.py builds the procedure from checked names and values.
2. This module wraps it: OMS captures every table as tab-separated text (read
   back here and shown as Markdown) and, if wanted, saves .spv and .pdf files
   into the output folder. GET FILE opens the original data read-only.
3. spss_worker.py, started with SPSS's Python (no shell, fixed arguments),
   submits the syntax and reports back.

The data file is never saved or changed: there is no SAVE command in any
syntax this server writes.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess  # nosec B404 - fixed argv, no shell; see run()
import tempfile
import time
from pathlib import Path

from . import fmt
from .config import Settings
from .data import Dataset
from .filters import FILTER_VAR, STRAIGHT_VAR
from .safety import SafetyError, clean_text
from .spss_syntax import path as sx_path

WORKER = Path(__file__).with_name("spss_worker.py")
MARKER = "SPSS_MCP_RESULT "
_OPENERS = {".sav": "GET FILE", ".zsav": "GET FILE", ".por": "IMPORT FILE"}


def _output_file(ds: Dataset, tool: str, ext: str, s: Settings) -> Path:
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", ds.path.stem)[:40] or "data"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    p = s.output_dir / f"{stem}-{tool}-{stamp}-{secrets.token_hex(3)}.{ext}"
    if p.exists() or p.is_symlink():
        raise SafetyError("Could not pick a new output file name. Try again.")
    return p


def tabtext_to_markdown(text: str, limit: int) -> str:
    """Turn OMS TABTEXT output into Markdown tables. All cell text is cleaned."""
    out: list[str] = []
    block: list[list[str]] = []
    skip_next_table = False

    def flush() -> None:
        nonlocal block, skip_next_table
        if block and not skip_next_table:
            width = max(len(r) for r in block)
            rows = [[clean_text(c, 80) for c in r] + [""] * (width - len(r)) for r in block]
            header = [c or " " for c in rows[0]]
            out.append(fmt.table(header, rows[1:]) if len(rows) > 1 else " | ".join(header))
        block, skip_next_table = [], False if block else skip_next_table

    for line in text.splitlines():
        if "\t" in line:
            block.append(line.split("\t"))
            continue
        flush()
        title = line.strip()
        if not title:
            continue
        if title == "Notes":
            skip_next_table = True
            continue
        out.append(f"**{clean_text(title, 200)}**")
    flush()
    return fmt.finish(out, limit)


def _spss_env(python: Path) -> dict[str, str]:
    """Environment for SPSS's Python: SPSS_HOME and PATH (and library paths on macOS),
    derived from where that Python sits. Only folders that exist are added."""
    env = dict(os.environ)
    py = python.resolve()
    home = None
    if py.parent.name.lower() == "python3":                      # Windows: <SPSS>/Python3/python.exe
        home = py.parent.parent
    elif py.parent.name == "bin" and py.parent.parent.name == "Python3":   # macOS: .../Python3/bin/python3
        resources = py.parent.parent.parent
        for cand in (resources.parent, resources.parent / "SPSS Statistics.app" / "Contents"):
            if (cand / "MacOS").is_dir() or (cand / "bin").is_dir():
                home = cand
        lib = py.parent.parent / "lib"
        if lib.is_dir():
            for key in ("DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH"):
                env[key] = os.pathsep.join(p for p in (str(lib), env.get(key, "")) if p)
    if home and home.is_dir():
        env["SPSS_HOME"] = str(home)
        extra = [str(p) for p in (home / "bin", home / "MacOS", home) if p.is_dir()]
        env["PATH"] = os.pathsep.join([*extra, env.get("PATH", "")])
    return env


def _clean_log(text: str) -> str:
    lines = [clean_text(line, 300) for line in text.splitlines()[-40:]]
    return "\n".join(line for line in lines if line)


def _execute(oms: list[str], body: list[str], text_file: Path, work: Path, s: Settings) -> tuple[dict | None, str, str]:
    """Run OMS + body in SPSS. Returns (worker result, tables as Markdown, end of SPSS log)."""
    if s.spss_python is None:
        raise SafetyError("The SPSS backend is not configured (set SPSS_MCP_BACKEND=spss and SPSS_MCP_SPSS_PYTHON).")
    log_file = work / "engine.log"
    result_file = work / "result.json"
    syntax = "\n".join([*oms, *body, "OMSEND."])
    request = json.dumps({"syntax": syntax, "log": str(log_file), "result": str(result_file)})
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        proc = subprocess.run(  # nosec B603 - argv is [configured SPSS python, our worker file]
            [str(s.spss_python), str(WORKER)],
            input=request.encode("utf-8"), capture_output=True, timeout=s.spss_timeout,
            cwd=work, shell=False, creationflags=flags, env=_spss_env(s.spss_python),
        )
    except subprocess.TimeoutExpired:
        raise SafetyError(f"SPSS did not finish within {s.spss_timeout} seconds (SPSS_MCP_SPSS_TIMEOUT).") from None
    except OSError as exc:
        raise SafetyError(f"Could not start SPSS's Python ({type(exc).__name__}). Check SPSS_MCP_SPSS_PYTHON.") from None
    result = None
    if result_file.exists():
        try:
            result = json.loads(result_file.read_text(encoding="utf-8"))
        except ValueError:
            result = None
    if result is None:
        for line in proc.stdout.decode("utf-8", "replace").splitlines():
            if MARKER in line:
                try:
                    result = json.loads(line.split(MARKER, 1)[1])
                except ValueError:
                    result = None
    tables = ""
    if text_file.exists():
        tables = tabtext_to_markdown(text_file.read_text(encoding="utf-8-sig", errors="replace"), s.max_output_chars)
    log_tail = log_file.read_text(encoding="utf-8", errors="replace")[-1500:] if log_file.exists() else ""
    if result is None and not log_tail.strip():
        log_tail = proc.stderr.decode("utf-8", "replace")[-1500:]
    return result, tables, log_tail


def _failure(result: dict | None, tables: str, log_tail: str, shown: str) -> SafetyError:
    detail = (result or {}).get("error") or "SPSS stopped without a result."
    msg = [f"## SPSS reported an error\n{clean_text(detail, 600)}"]
    if tables:
        msg.append(tables)
    cleaned = _clean_log(log_tail)
    if cleaned:
        msg.append("SPSS log (end, cleaned):\n\n" + cleaned)
    if shown:
        msg.append(shown)
    return SafetyError("\n\n".join(msg))


def _text_oms(text_file: Path) -> str:
    return f"OMS /TAG='mcp_text' /SELECT TABLES WARNINGS\n  /DESTINATION FORMAT=TABTEXT OUTFILE={sx_path(text_file)}."


def check(s: Settings) -> str:
    """Start SPSS, ask for its version, and report whether it works."""
    work = Path(tempfile.mkdtemp(prefix="spss-mcp-"))
    try:
        text_file = work / "tables.txt"
        result, tables, log_tail = _execute([_text_oms(text_file)], ["SHOW VERSION."], text_file, work, s)
        if not result or not result.get("ok"):
            raise _failure(result, tables, log_tail, "")
        return "## SPSS connection works\n" + (tables or "SPSS started and ran a command.")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run(ds: Dataset, tool: str, selection: list[str], procedure: list[str], preamble: str,
        s: Settings) -> str:
    opener = _OPENERS.get(ds.path.suffix.lower())
    if opener is None:
        raise SafetyError("The SPSS backend opens .sav, .zsav and .por files. Save a CSV as .sav in SPSS first.")
    lower = {c.lower() for c in ds.df.columns}
    if selection and (FILTER_VAR in lower or STRAIGHT_VAR in lower):
        raise SafetyError(f"The file already has a variable named {FILTER_VAR} or {STRAIGHT_VAR}; rename it to use filters.")

    used = "\n".join([*selection, *procedure])
    clash = sorted(n for n in ds.renamed if re.search(rf"(?<![\w.@#$]){re.escape(n)}(?![\w@#$])", used))
    if clash:
        raise SafetyError(f"'{clash[0]}' is a cleaned-up version of an unusual variable name in the file, "
                          "so SPSS wouldn't find it. Rename it in SPSS to a plain name first.")

    work = Path(tempfile.mkdtemp(prefix="spss-mcp-"))
    try:
        text_file = work / "tables.txt"
        saved: list[Path] = []
        oms = [_text_oms(text_file)]
        if "spv" in s.spss_save:
            spv = _output_file(ds, tool, "spv", s)
            oms.append(f"OMS /TAG='mcp_spv' /SELECT ALL\n  /DESTINATION FORMAT=SPV OUTFILE={sx_path(spv)}.")
            saved.append(spv)
        if "pdf" in s.spss_save:
            pdf = _output_file(ds, tool, "pdf", s)
            oms.append(f"OMS /TAG='mcp_pdf' /SELECT ALL\n  /DESTINATION FORMAT=PDF OUTFILE={sx_path(pdf)}.")
            saved.append(pdf)
        body = [f"{opener}={sx_path(ds.path)}.", *selection, *procedure]
        result, tables, log_tail = _execute(oms, body, text_file, work, s)
        shown = "Syntax run in SPSS:\n```\n" + "\n".join([f"{opener}='{clean_text(ds.path.name, 100)}'.", *selection, *procedure]) + "\n```"
        if not result or not result.get("ok"):
            raise _failure(result, tables, log_tail, shown)
        files = [p for p in saved if p.exists()]
        if preamble:
            preamble += "\n\nThe counts above are from the server's own pass over the file; SPSS applied the same selection with the syntax shown."
        parts = [f"## Results from IBM SPSS Statistics\nFile: `{clean_text(ds.path.name, 100)}`", preamble,
                 tables or "SPSS produced no tables.", shown]
        if files:
            parts.append("Saved in the output folder: " + ", ".join(f"`{p.name}`" for p in files))
        return fmt.finish(parts, s.max_output_chars)
    finally:
        shutil.rmtree(work, ignore_errors=True)
