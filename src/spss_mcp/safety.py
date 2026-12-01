"""Every check that stands between a tool argument and the filesystem.

Rules:
- Reads only from the configured data folders, after resolving symlinks,
  only regular files, only known data extensions, only under the size limit.
- Writes only into the output folder, only to a bare file name with a known
  extension, never over an existing file.
- Text that comes out of a data file (labels, string values) is untrusted.
  It is cleaned and shortened before it goes back to the model.
"""

from __future__ import annotations

import os
import re
import secrets
import unicodedata
from pathlib import Path

from .config import Settings


class SafetyError(ValueError):
    """A request was refused for safety reasons. The message is safe to show."""


_MAX_PATH_CHARS = 1024
_SAFE_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,99}$")
_SAFE_VARNAME = re.compile(r"^[^\W\d][\w.@#$]{0,63}$", re.UNICODE)
_WINDOWS_RESERVED = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def _within(path: Path, roots: tuple[Path, ...]) -> bool:
    return any(path == r or path.is_relative_to(r) for r in roots)


def resolve_input_file(raw: str, settings: Settings) -> Path:
    """Turn a user-supplied path into a safe, resolved path to an existing data file."""
    if not isinstance(raw, str) or not raw.strip():
        raise SafetyError("A file path is required.")
    if "\x00" in raw or len(raw) > _MAX_PATH_CHARS:
        raise SafetyError("That file path is not valid.")
    raw = raw.strip()

    candidate = Path(raw).expanduser()
    tries: list[Path] = []
    if candidate.is_absolute():
        tries.append(candidate)
    else:
        tries.extend(root / candidate for root in settings.data_dirs)

    for attempt in tries:
        try:
            resolved = attempt.resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        if not _within(resolved, settings.data_dirs):
            continue
        if not resolved.is_file():
            continue
        if resolved.suffix.lower() not in settings.read_extensions:
            raise SafetyError(
                "Only .sav, .zsav, .por, .csv and .tsv files can be opened."
            )
        size = resolved.stat().st_size
        if size > settings.max_file_mb * 1024 * 1024:
            raise SafetyError(
                f"The file is larger than the {settings.max_file_mb} MB limit."
            )
        return resolved

    raise SafetyError(
        "File not found inside the allowed data folders. "
        "Use list_data_files to see what is available."
    )


def output_path(filename: str, settings: Settings) -> Path:
    """A safe, new path inside the output folder for a bare file name."""
    if not isinstance(filename, str):
        raise SafetyError("A file name is required.")
    name = filename.strip()
    if not _SAFE_FILENAME.fullmatch(name) or ".." in name:
        raise SafetyError(
            "Use a plain file name (letters, numbers, spaces, '_', '-', '.'), "
            "with no folders, such as 'survey_scored.sav'."
        )
    ext = Path(name).suffix.lower()
    if ext not in settings.write_extensions:
        raise SafetyError("New files must end in .sav or .csv.")
    if Path(name).stem.lower() in _WINDOWS_RESERVED:
        raise SafetyError("That file name is reserved on Windows. Pick another.")
    target = settings.output_dir / name
    if target.parent.resolve(strict=True) != settings.output_dir:
        raise SafetyError("That file name is not valid.")
    if target.exists() or target.is_symlink():
        raise SafetyError(
            f"'{name}' already exists in the output folder. Choose a new name; "
            "this server never overwrites files."
        )
    return target


def publish_new_file(tmp: Path, final: Path) -> None:
    """Move a finished temp file to its final name without ever overwriting."""
    try:
        os.link(tmp, final)  # fails if final exists: no overwrite, no race
    except FileExistsError:
        raise SafetyError(
            f"'{final.name}' already exists in the output folder. Choose a new name."
        ) from None
    except OSError:
        # Filesystems without hard links: fall back to an exclusive create + copy.
        with open(tmp, "rb") as src, open(final, "xb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
    finally:
        tmp.unlink(missing_ok=True)


def temp_path_for(final: Path) -> Path:
    return final.with_name(f".tmp-{secrets.token_hex(8)}{final.suffix}")


def clean_text(value: object, limit: int = 120) -> str:
    """Make untrusted text from a data file safe to show in a Markdown table."""
    text = "" if value is None else str(value)
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        ch if unicodedata.category(ch)[0] != "C" else " " for ch in text
    )
    text = " ".join(text.split())
    # Swap characters that could break a Markdown table or open code/HTML for
    # look-alikes, so names stay readable and copyable without escapes.
    text = text.translate(str.maketrans({"|": "¦", "`": "'", "<": "‹", ">": "›"}))
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def check_variable_name(name: str) -> str:
    """Basic shape check for a new variable name (SPSS rules, ASCII-friendly)."""
    if not isinstance(name, str) or not _SAFE_VARNAME.fullmatch(name.strip()):
        raise SafetyError(
            "Variable names must start with a letter and use only letters, "
            "numbers and _ (64 characters at most)."
        )
    return name.strip()
