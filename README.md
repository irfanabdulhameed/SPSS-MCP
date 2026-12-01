# SPSS-MCP

An [MCP](https://modelcontextprotocol.io) server that lets Claude (or any MCP client) run statistics on SPSS data files and report the results in the same tables IBM SPSS Statistics prints.

- Opens `.sav`, `.zsav`, `.por`, `.csv` and `.tsv` files, with variable labels, value labels and user-missing values.
- SPSS-style results, computed in Python with the formulas SPSS uses. Ten procedures are checked against real SPSS output (see [Accuracy](#accuracy)).
- No SPSS licence needed. It does not drive IBM SPSS itself; everything runs locally in Python.
- Locked down by design. See [Security](#security).

## What it can do

| Area | Tools |
|---|---|
| Explore | `list_data_files`, `describe_dataset`, `preview_rows`, `server_info` |
| Describe | `frequencies`, `descriptives`, `crosstabs` (chi-square, Fisher's exact, phi, Cramér's V) |
| Compare means | `t_test` (one-sample, independent with Levene and Welch, paired), `one_way_anova` (Levene, Welch, Tukey HSD), `general_linear_model` (factorial ANOVA / ANCOVA, Type III) |
| Relationships | `correlations` (Pearson, Spearman, Kendall's tau-b), `linear_regression` (Beta, CI, VIF, Durbin-Watson), `logistic_regression` (binary) |
| Nonparametric | `nonparametric_test`: Mann-Whitney U, Wilcoxon signed ranks, Kruskal-Wallis, Friedman |
| Assumptions | `normality_test` (Kolmogorov-Smirnov with Lilliefors correction, Shapiro-Wilk) |
| Scales | `reliability_analysis` (Cronbach's alpha, item-total statistics), `factor_analysis` (PCA, KMO, Bartlett, varimax) |
| Prepare data | `compute_scale_score`, `reverse_code`, `recode_values`. Each one writes a **new** file and never changes the original. |

Every result also shows the equivalent SPSS syntax, so you can reproduce it in SPSS.

## Install

You need Python 3.12 or newer.

```bash
git clone https://github.com/irfanabdulhameed/SPSS-MCP.git
cd SPSS-MCP
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install .          # Windows: .venv\Scripts\pip install .
```

Tested on macOS with Python 3.12 and 3.15. It should also work on Windows and Linux, but they haven't been tested yet. `requirements.lock` records the exact versions from that test environment, for reference. The normal install above picks compatible versions for your Python.

## Connect it

Put your data files in one folder, for example `~/Documents/SPSS-MCP`. The server can only see that folder.

**Claude Desktop**: open *Settings → Developer → Edit Config* and add:

```json
{
  "mcpServers": {
    "spss": {
      "command": "/full/path/to/SPSS-MCP/.venv/bin/spss-mcp",
      "env": { "SPSS_MCP_DATA_DIRS": "/Users/you/Documents/SPSS-MCP" }
    }
  }
}
```

On Windows, use `C:\\path\\to\\SPSS-MCP\\.venv\\Scripts\\spss-mcp.exe` and a Windows folder path. Restart Claude Desktop afterwards.

**Claude Code**:

```bash
claude mcp add spss --env SPSS_MCP_DATA_DIRS="$HOME/Documents/SPSS-MCP" -- /full/path/to/SPSS-MCP/.venv/bin/spss-mcp
```

Then ask, for example: *"Describe survey.sav, then check the reliability of q1–q10 and run a t-test of engagement by gender."*

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `SPSS_MCP_DATA_DIRS` | `~/Documents/SPSS-MCP` | Folders the server may read. Separate several with `:` (macOS/Linux) or `;` (Windows). |
| `SPSS_MCP_OUTPUT_DIR` | `<first data folder>/output` | Where new files are written. Must be inside a data folder. |
| `SPSS_MCP_MAX_FILE_MB` | `200` | Largest file the server will open. |

## Security

- **No code execution.** There is no "run syntax" or "run Python" tool, and no expression language. Each tool is a fixed procedure with typed, range-checked inputs. Variable names are matched against the file's own variable list and never evaluated, so a hostile name in a data file stays plain text.
- **Folder sandbox.** The server reads only inside the configured folders. Paths are resolved with symlinks followed before they are checked, so `../`, absolute paths and symlinks that point outside are all refused. It also refuses unknown file types and oversized files, and it won't use the filesystem root or the whole home folder as a data folder.
- **No overwrites.** New files go only into the output folder, under plain file names ending in `.sav` or `.csv`. An existing file is never replaced: an atomic create-if-absent step means even a symlink planted in the output folder can't redirect a write.
- **Safe CSV export.** Text cells that start with `=`, `+`, `-` or `@` get a leading `'`, so a spreadsheet won't run them as formulas.
- **Untrusted labels.** Labels and text from data files are stripped of control characters and Markdown/HTML-breaking symbols, and shortened before they reach the model. The server also tells the model to treat them as data, never instructions.
- **No network.** The server talks to the MCP client over stdio only. It opens no port and makes no outbound connections.
- **Limited data sharing.** Analyses send summary tables to the model. Only `preview_rows` sends raw cases, at most 50 rows. Avoid it for sensitive data.
- **Checked automatically.** The test suite covers path traversal, symlink escapes, overwrite attempts, hostile names and labels, and CSV injection, and it fails if dangerous calls (`eval`, `exec`, `subprocess`, `pickle`, network libraries) appear in the source. Bandit reports no issues, and `pip-audit` finds no known vulnerabilities in the pinned dependencies.

See [SECURITY.md](SECURITY.md) to report a problem.

## Accuracy

`tests/test_matches_spss.py` checks results against IBM SPSS Statistics output for the same files:

- paired t-test
- Wilcoxon signed ranks
- Mann-Whitney U
- crosstabs with chi-square
- Kruskal-Wallis
- Cronbach's alpha
- tests of normality
- binary logistic regression
- UNIANOVA (Type III)
- principal components

Not yet checked against SPSS output: frequencies, descriptives, one-sample and independent t-tests, one-way ANOVA (Welch, Tukey), correlations, linear regression, Friedman and varimax rotation. They use the standard SPSS formulas and pass internal consistency checks.

Details worth knowing:

- User-defined missing values are treated as missing, as SPSS does.
- Correlations use pairwise deletion. Regression, reliability and factor analysis use listwise deletion. These are the SPSS defaults.
- Factor loadings can differ from SPSS in sign, because the sign of each component is arbitrary.
- Exact p-values for small-sample nonparametric tests are not provided. The asymptotic p-values match SPSS.

## Development

```bash
.venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest
```

## Licence

MIT. See [LICENSE](LICENSE). The sample data in `tests/fixtures` comes from another MIT-licensed project; see [tests/fixtures/NOTICE.md](tests/fixtures/NOTICE.md).
