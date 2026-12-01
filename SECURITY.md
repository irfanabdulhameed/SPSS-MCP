# Security policy

## Reporting a problem

Please report security issues privately through GitHub:
**Security → Report a vulnerability** on this repository. Don't open a public issue.
Include the steps to reproduce and what you expected to happen.

## Scope

In scope: anything that lets a tool call or a data file
- read or list files outside the configured data folders,
- write, overwrite or delete any file other than a new file in the output folder,
- run code, commands or SPSS syntax other than what the tools build,
- reach the network.

## Design rules

- No tool accepts code, SPSS syntax or expressions. Case filters are structured data.
- SPSS syntax (SPSS backend) is built only in `spss_syntax.py`, from checked names, finite numbers and quoted text without line breaks. It never contains SAVE, HOST, INSERT, INCLUDE or BEGIN PROGRAM.
- The only process the server starts is the configured SPSS Python running the package's worker script, with a fixed argument list, no shell and a timeout.
- Paths are resolved, with symlinks followed, before they are checked against the allowed folders.
- Writes are create-only, into the output folder.
- Text from data files is treated as untrusted and cleaned before display.
- Dependencies are limited to well-known libraries: the MCP SDK, pyreadstat, pandas, numpy, scipy and statsmodels.
