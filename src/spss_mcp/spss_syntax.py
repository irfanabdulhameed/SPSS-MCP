"""Builds SPSS command syntax from checked inputs. Nothing else writes syntax.

Safety rules:
- Variable names must be plain SPSS names (letters, digits, _ . @ # $), not
  reserved words. Anything else is refused; it is never quoted or escaped
  into the syntax.
- Numbers are written from floats, and must be finite.
- Text values and file paths go inside single quotes with quotes doubled,
  and may not contain line breaks or control characters.
- There is no way to pass raw syntax in from a tool call.
"""

from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path

from .safety import SafetyError

_NAME = re.compile(r"^[^\W\d_][\w.@#$]{0,63}$", re.UNICODE)
_RESERVED = {"ALL", "AND", "BY", "EQ", "GE", "GT", "LE", "LT", "NE", "NOT", "OR", "TO", "WITH"}


def name(n: str) -> str:
    if not isinstance(n, str) or not _NAME.fullmatch(n) or n.endswith(".") or n.upper() in _RESERVED:
        raise SafetyError(
            f"'{str(n)[:64]}' can't be used with the SPSS backend: SPSS variable names must start "
            "with a letter and use only letters, digits and _ . @ # $."
        )
    return n


def names(ns) -> str:
    return " ".join(name(n) for n in ns)


def number(v) -> str:
    f = float(v)
    if not math.isfinite(f):
        raise SafetyError("Numbers must be finite.")
    return str(int(f)) if f.is_integer() and abs(f) < 1e15 else format(f, ".15g")


def _plain(text: str, limit: int) -> str:
    if any(unicodedata.category(ch)[0] == "C" for ch in text):
        raise SafetyError("Text values can't contain line breaks or control characters.")
    if len(text) > limit:
        raise SafetyError(f"Text values are limited to {limit} characters.")
    return text


def string(v) -> str:
    return "'" + _plain(str(v), 255).replace("'", "''") + "'"


def path(p: Path) -> str:
    # SPSS accepts forward slashes on every platform; they avoid backslash surprises on Windows.
    return "'" + _plain(str(p).replace("\\", "/"), 1024).replace("'", "''") + "'"


def value(v) -> str:
    """A data value: numbers bare, text quoted."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return number(v)
    return string(v)


# ── Procedures ───────────────────────────────────────────────────────────────

def frequencies(variables) -> list[str]:
    return [f"FREQUENCIES VARIABLES={names(variables)}",
            "  /STATISTICS=MEAN MEDIAN MODE STDDEV MINIMUM MAXIMUM",
            "  /ORDER=ANALYSIS."]


def descriptives(variables) -> list[str]:
    return [f"DESCRIPTIVES VARIABLES={names(variables)}",
            "  /STATISTICS=MEAN STDDEV MIN MAX SKEWNESS KURTOSIS."]


def crosstabs(row, column, percentages) -> list[str]:
    pct = set(percentages or [])
    cells = ["COUNT", "EXPECTED"] + [k.upper() for k in ("row", "column", "total") if k in pct]
    return [f"CROSSTABS /TABLES={name(row)} BY {name(column)}",
            "  /FORMAT=AVALUE TABLES",
            "  /STATISTICS=CHISQ PHI",
            f"  /CELLS={' '.join(cells)}",
            "  /COUNT ROUND CELL."]


def t_test_one_sample(variables, test_value) -> list[str]:
    return [f"T-TEST /TESTVAL={number(test_value)}",
            "  /MISSING=ANALYSIS",
            f"  /VARIABLES={names(variables)}",
            "  /CRITERIA=CI(.95)."]


def t_test_independent(variables, group, g1, g2) -> list[str]:
    return [f"T-TEST GROUPS={name(group)}({value(g1)} {value(g2)})",
            "  /MISSING=ANALYSIS",
            f"  /VARIABLES={names(variables)}",
            "  /CRITERIA=CI(.95)."]


def t_test_paired(pairs) -> list[str]:
    first = names(p[0] for p in pairs)
    second = names(p[1] for p in pairs)
    return [f"T-TEST PAIRS={first} WITH {second} (PAIRED)",
            "  /CRITERIA=CI(.9500)",
            "  /MISSING=ANALYSIS."]


def one_way_anova(dependent, factor, post_hoc) -> list[str]:
    lines = [f"ONEWAY {name(dependent)} BY {name(factor)}",
             "  /STATISTICS DESCRIPTIVES HOMOGENEITY WELCH",
             "  /MISSING ANALYSIS"]
    if post_hoc:
        lines.append("  /POSTHOC=TUKEY ALPHA(0.05)")
    lines[-1] += "."
    return lines


def general_linear_model(dependent, factors, covariates) -> list[str]:
    import itertools
    facs = [name(f) for f in factors]
    covs = [name(c) for c in covariates or []]
    terms = []
    for r in range(1, len(facs) + 1):
        terms += ["*".join(c) for c in itertools.combinations(facs, r)]
    terms += covs
    head = f"UNIANOVA {name(dependent)} BY {' '.join(facs)}" + (f" WITH {' '.join(covs)}" if covs else "")
    return [head,
            "  /METHOD=SSTYPE(3)",
            "  /INTERCEPT=INCLUDE",
            "  /PRINT=DESCRIPTIVE ETASQ HOMOGENEITY",
            "  /CRITERIA=ALPHA(.05)",
            f"  /DESIGN={' '.join(terms)}."]


def correlations(variables, method) -> list[str]:
    if method == "pearson":
        return [f"CORRELATIONS /VARIABLES={names(variables)}",
                "  /PRINT=TWOTAIL NOSIG",
                "  /MISSING=PAIRWISE."]
    return [f"NONPAR CORR /VARIABLES={names(variables)}",
            f"  /PRINT={'SPEARMAN' if method == 'spearman' else 'KENDALL'} TWOTAIL NOSIG",
            "  /MISSING=PAIRWISE."]


def linear_regression(dependent, predictors) -> list[str]:
    return ["REGRESSION",
            "  /MISSING LISTWISE",
            "  /STATISTICS COEFF OUTS CI(95) R ANOVA COLLIN TOL",
            "  /CRITERIA=PIN(.05) POUT(.10)",
            "  /NOORIGIN",
            f"  /DEPENDENT {name(dependent)}",
            f"  /METHOD=ENTER {names(predictors)}",
            "  /RESIDUALS DURBIN."]


def logistic_regression(dependent, predictors) -> list[str]:
    return [f"LOGISTIC REGRESSION VARIABLES {name(dependent)}",
            f"  /METHOD=ENTER {names(predictors)}",
            "  /PRINT=CI(95)",
            "  /CRITERIA=PIN(.05) POUT(.10) ITERATE(20) CUT(.5)."]


def _code(v) -> str:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not float(v).is_integer():
        raise SafetyError("With the SPSS backend, nonparametric group codes must be whole numbers.")
    return number(v)


def mann_whitney(variable, group, g1, g2) -> list[str]:
    return [f"NPAR TESTS /M-W={name(variable)} BY {name(group)}({_code(g1)} {_code(g2)})",
            "  /MISSING ANALYSIS."]


def kruskal_wallis(variable, group, low, high) -> list[str]:
    return [f"NPAR TESTS /K-W={name(variable)} BY {name(group)}({_code(low)} {_code(high)})",
            "  /MISSING ANALYSIS."]


def wilcoxon(pairs) -> list[str]:
    return [f"NPAR TESTS /WILCOXON={names(p[0] for p in pairs)} WITH {names(p[1] for p in pairs)} (PAIRED)",
            "  /MISSING ANALYSIS."]


def friedman(variables) -> list[str]:
    return [f"NPAR TESTS /FRIEDMAN={names(variables)}", "  /MISSING LISTWISE."]


def normality(variables) -> list[str]:
    return [f"EXAMINE VARIABLES={names(variables)}",
            "  /PLOT NPPLOT",
            "  /STATISTICS DESCRIPTIVES",
            "  /CINTERVAL 95",
            "  /MISSING LISTWISE",
            "  /NOTOTAL."]


RELIABILITY_STATS = ("descriptive", "scale", "corr")


def reliability(items, scale_name, statistics) -> list[str]:
    chosen = set(RELIABILITY_STATS if statistics is None else statistics)
    stats = [x.upper() for x in RELIABILITY_STATS if x in chosen]
    return [f"RELIABILITY /VARIABLES={names(items)}",
            f"  /SCALE({string(scale_name)}) ALL",
            "  /MODEL=ALPHA",
            *([f"  /STATISTICS={' '.join(stats)}"] if stats else []),
            "  /SUMMARY=TOTAL."]


def factor_analysis(variables, n_factors, rotation) -> list[str]:
    crit = f"FACTORS({int(n_factors)})" if n_factors else "MINEIGEN(1)"
    return [f"FACTOR /VARIABLES {names(variables)}",
            "  /MISSING LISTWISE",
            f"  /ANALYSIS {names(variables)}",
            "  /PRINT INITIAL KMO EXTRACTION ROTATION",
            f"  /CRITERIA {crit} ITERATE(25)",
            "  /EXTRACTION PC",
            "  /CRITERIA ITERATE(25)",
            f"  /ROTATION {'VARIMAX' if rotation == 'varimax' else 'NOROTATE'}."]
