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


def load_settings() -> Settings:
    """Build settings from the environment.

    SPSS_MCP_DATA_DIRS   folders the server may read (separated by os.pathsep:
                         ':' on macOS/Linux, ';' on Windows). Default:
                         ~/Documents/SPSS-MCP
    SPSS_MCP_OUTPUT_DIR  where new files are written. Must sit inside one of the
                         data folders. Default: <first data folder>/output
    SPSS_MCP_MAX_FILE_MB largest file the server will open (default 200)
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

    return Settings(
        data_dirs=tuple(resolved),
        output_dir=out_resolved,
        max_file_mb=_int_env("SPSS_MCP_MAX_FILE_MB", 200, 1, 4096),
    )
