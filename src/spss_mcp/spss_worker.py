"""Runs inside the Python that ships with IBM SPSS Statistics.

The server starts this file with SPSS's Python, sends one JSON request on
stdin, and reads one result line from stdout. The syntax it submits is always
built by spss_syntax.py in the server; this script never builds or changes it.

Kept free of third-party imports and of syntax newer than Python 3.8, so it
runs on any SPSS-bundled Python.
"""

import json
import os
import sys

MARKER = "SPSS_MCP_RESULT "


_REQUEST_COPY = []


def main():
    raw = sys.stdin.read()
    _REQUEST_COPY.append(raw)
    request = json.loads(raw)
    result = {"ok": False, "error": None, "error_level": None}

    # SPSS writes progress and log text to stdout/stderr. Send all of it to a
    # private log file so the only thing on the real stdout is our result line.
    real_stdout = os.dup(1)
    log_fd = os.open(request["log"], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.dup2(log_fd, 1)
    os.dup2(log_fd, 2)
    try:
        try:
            import spss  # noqa: F401  (only exists in SPSS's Python)
        except ImportError as exc:
            result["error"] = ("Could not import SPSS's 'spss' module (" + type(exc).__name__ + ": " + str(exc)[:300] +
                               "). Python used: " + sys.executable + " (" + sys.version.split()[0] + "). "
                               "SPSS_MCP_SPSS_PYTHON must point to the Python inside the SPSS installation, "
                               "for example <SPSS folder>\\Python3\\python.exe.")
            return result
        try:
            if hasattr(spss, "StartSPSS"):
                spss.StartSPSS()
        except Exception as exc:  # already started by the import on some versions
            result.setdefault("notes", []).append("StartSPSS: " + str(exc)[:200])
        try:
            spss.Submit(request["syntax"])
            result["ok"] = True
        except Exception as exc:  # spss.SpssError for syntax/data errors
            result["error"] = str(exc)[:2000]
        try:
            result["error_level"] = spss.GetLastErrorLevel()
        except Exception as exc:
            result.setdefault("notes", []).append("GetLastErrorLevel: " + str(exc)[:200])
        try:
            spss.Submit("OMSEND.")  # make sure output files are closed even after an error
        except Exception as exc:  # normal when the main syntax already ended OMS
            result.setdefault("notes", []).append("OMSEND: " + str(exc)[:200])
        try:
            if hasattr(spss, "StopSPSS"):
                spss.StopSPSS()
        except Exception as exc:
            result.setdefault("notes", []).append("StopSPSS: " + str(exc)[:200])
        return result
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(real_stdout, 1)
        os.close(log_fd)


if __name__ == "__main__":
    out = main()
    payload = json.dumps(out)
    # The result goes to a file the server named (immune to stray SPSS output),
    # and to stdout as a fallback.
    try:
        with open(json.loads(_REQUEST_COPY[0])["result"], "w", encoding="utf-8") as fh:
            fh.write(payload)
    except Exception as exc:  # the stdout copy below still carries the result
        sys.stderr.write("result file: " + str(exc)[:200])
    os.write(1, ("\n" + MARKER + payload + "\n").encode("utf-8"))
