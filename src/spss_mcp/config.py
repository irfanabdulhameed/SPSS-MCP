"""Settings, read once from environment variables.

Every setting has a safe default. Nothing here reaches the network.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_DATA_DIR = Path.home() / "Documents" / "SPSS-MCP"

READ_EXTENSIONS = frozenset({".sav", ".zsav", ".por", ".csv", ".tsv"})
WRITE_EXTENSIONS = frozenset({".sav", ".csv"})


def _int_env(name: str, default: int, low: int, high: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(low, min(high, value))


@dataclass(frozen=True)
class Settings:
    data_dirs: tuple[Path, ...]
    output_dir: Path
    max_file_mb: int = 200
    max_preview_rows: int = 50
    max_variables: int = 100
    max_output_chars: int = 60_000
    read_extensions: frozenset[str] = field(default=READ_EXTENSIONS)
    write_extensions: frozenset[str] = field(default=WRITE_EXTENSIONS)
    backend: str = "python"            # "python" or "spss"
    spss_python: Path | None = None    # SPSS's own Python, which can `import spss`
    spss_timeout: int = 300
    spss_save: frozenset[str] = field(default=frozenset({"spv", "pdf"}))


def load_settings() -> Settings:
    """Build settings from the environment.

    SPSS_MCP_DATA_DIRS   folders the server may read (separated by os.pathsep:
                         ':' on macOS/Linux, ';' on Windows). Default:
                         ~/Documents/SPSS-MCP
    SPSS_MCP_OUTPUT_DIR  where new files are written. Must sit inside one of the
                         data folders. Default: <first data folder>/output
    SPSS_MCP_MAX_FILE_MB largest file the server will open (default 200)
    SPSS_MCP_BACKEND     "python" (default) or "spss" to run procedures in IBM SPSS
    SPSS_MCP_SPSS_PYTHON path to the Python bundled with SPSS, e.g.
                         C:\\Program Files\\IBM\\SPSS Statistics\\Python3\\python.exe
    SPSS_MCP_SPSS_TIMEOUT seconds before an SPSS run is stopped (default 300)
    SPSS_MCP_SPSS_SAVE   SPSS output files to keep: "spv,pdf" (default), "spv", "pdf" or "none"
    """
    raw_dirs = os.environ.get("SPSS_MCP_DATA_DIRS", "").strip()
    dirs: list[Path] = []
    if raw_dirs:
        for part in raw_dirs.split(os.pathsep):
            part = part.strip()
            if part:
                dirs.append(Path(part).expanduser())
    if not dirs:
        dirs = [DEFAULT_DATA_DIR]

    resolved: list[Path] = []
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        r = d.resolve(strict=True)
        if r == Path(r.anchor):
            raise SystemExit(
                f"Refusing to use the filesystem root ({r}) as a data folder. "
                "Set SPSS_MCP_DATA_DIRS to a specific folder."
            )
        if r == Path.home().resolve():
            raise SystemExit(
                "Refusing to use the whole home folder as a data folder. "
                "Set SPSS_MCP_DATA_DIRS to a specific folder, such as ~/Documents/SPSS-MCP."
            )
        if r not in resolved:
            resolved.append(r)

    raw_out = os.environ.get("SPSS_MCP_OUTPUT_DIR", "").strip()
    out = Path(raw_out).expanduser() if raw_out else resolved[0] / "output"
    out.mkdir(parents=True, exist_ok=True)
    out_resolved = out.resolve(strict=True)
    if not any(out_resolved.is_relative_to(d) for d in resolved):
        raise SystemExit("SPSS_MCP_OUTPUT_DIR must be inside one of the data folders.")

    backend = os.environ.get("SPSS_MCP_BACKEND", "python").strip().lower() or "python"
    if backend not in ("python", "spss"):
        raise SystemExit('SPSS_MCP_BACKEND must be "python" or "spss".')
    spss_python = None
    if backend == "spss":
        raw_py = os.environ.get("SPSS_MCP_SPSS_PYTHON", "").strip()
        if not raw_py:
            raise SystemExit(
                "SPSS_MCP_BACKEND=spss needs SPSS_MCP_SPSS_PYTHON: the path to the Python that "
                "comes with SPSS (for example <SPSS folder>\\Python3\\python.exe)."
            )
        spss_python = Path(raw_py).expanduser()
        if not spss_python.is_absolute() or not spss_python.is_file():
            raise SystemExit(f"SPSS_MCP_SPSS_PYTHON is not an existing file: {spss_python}")
        if not spss_python.name.lower().startswith("python"):
            raise SystemExit("SPSS_MCP_SPSS_PYTHON must point to a python executable.")
    raw_save = os.environ.get("SPSS_MCP_SPSS_SAVE", "spv,pdf").strip().lower()
    save = frozenset(x.strip() for x in raw_save.split(",") if x.strip() in ("spv", "pdf"))

    return Settings(
        data_dirs=tuple(resolved),
        output_dir=out_resolved,
        max_file_mb=_int_env("SPSS_MCP_MAX_FILE_MB", 200, 1, 4096),
        backend=backend,
        spss_python=spss_python,
        spss_timeout=_int_env("SPSS_MCP_SPSS_TIMEOUT", 300, 10, 3600),
        spss_save=save,
    )
