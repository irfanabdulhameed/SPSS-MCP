"""Statistical procedures, computed to match IBM SPSS Statistics output.

All maths runs on numpy, scipy and statsmodels arrays. No formula strings are
built from variable names, so a hostile name in a data file can never be
evaluated as code.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
from scipy import stats as st

from . import fmt
from .config import Settings
from .data import Dataset, pick
from .safety import SafetyError, clean_text

warnings.filterwarnings("ignore", category=RuntimeWarning)


def _need(n: int, minimum: int, what: str) -> None:
    if n < minimum:
        raise SafetyError(f"Not enough valid cases for {what} (need {minimum}, have {n}).")


def _skew_se(n: int) -> float:
    return math.sqrt(6 * n * (n - 1) / ((n - 2) * (n + 1) * (n + 3))) if n > 2 else float("nan")


def _kurt_se(n: int) -> float:
    return 2 * _skew_se(n) * math.sqrt((n * n - 1) / ((n - 3) * (n + 5))) if n > 3 else float("nan")


def _two_groups(ds: Dataset, group: str, g1, g2) -> tuple[object, object]:
    vals = pd.Series(ds.df[group].dropna().unique())
    if g1 is None or g2 is None:
        if len(vals) != 2:
            raise SafetyError(
                f"'{group}' has {len(vals)} distinct values. Give group1 and group2 "
                "to say which two groups to compare."
            )
        a, b = sorted(vals.tolist())
        return a, b
    out = []
    for g in (g1, g2):
        hit = [v for v in vals if v == g or str(v) == str(g)
               or (_isnum(v) and _isnum(g) and float(v) == float(g))]
        if not hit:
            raise SafetyError(f"Value {str(g)[:40]!r} does not occur in '{group}'.")
        out.append(hit[0])
    return out[0], out[1]


def _isnum(x) -> bool:
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


# ── Descriptive ──────────────────────────────────────────────────────────────

def frequencies(ds: Dataset, variables, s: Settings) -> str:
    cols = pick(ds, variables, s)
    parts = [fmt.header("Frequencies", ds)]
    for c in cols:
        series = ds.df[c]
        valid = series.dropna()
        n_total, n_valid = len(series), len(valid)
        missing = n_total - n_valid
        parts.append(f"### {fmt.var(ds, c)}")
        if pd.api.types.is_numeric_dtype(series) and n_valid:
            mode_vals = valid.mode()
            stats_rows = [
                ["N valid", n_valid], ["N missing", missing],
                ["Mean", fmt.num(valid.mean(), 4)], ["Median", fmt.num(valid.median(), 4)],
                ["Mode", fmt.num(mode_vals.min(), 2) + (" (multiple modes; smallest shown)" if len(mode_vals) > 1 else "")],
                ["Std. Deviation", fmt.num(valid.std(ddof=1), 5)],
                ["Minimum", fmt.num(valid.min(), 2)], ["Maximum", fmt.num(valid.max(), 2)],
            ]
            parts.append(fmt.table(["Statistic", "Value"], stats_rows))
        counts = valid.value_counts().sort_index()
        if len(counts) > 60:
            parts.append(f"{len(counts)} distinct values: frequency table skipped. "
                         "Use descriptives for a continuous variable.")
            continue
        rows, cum = [], 0.0
        for value, freq in counts.items():
            vp = 100 * freq / n_valid
            cum += vp
            rows.append([fmt.vlabel(ds, c, value), freq, fmt.num(100 * freq / n_total, 1),
                         fmt.num(vp, 1), fmt.num(cum, 1)])
        rows.append(["**Total valid**", n_valid, fmt.num(100 * n_valid / n_total if n_total else 0, 1), "100.0", ""])
        if missing:
            rows.append(["Missing", missing, fmt.num(100 * missing / n_total, 1), "", ""])
        rows.append(["**Total**", n_total, "100.0", "", ""])
        parts.append(fmt.table(["Value", "Frequency", "Percent", "Valid Percent", "Cumulative Percent"], rows))
    parts.append(fmt.syntax(f"FREQUENCIES VARIABLES={' '.join(cols)}",
                            "  /STATISTICS=MEAN MEDIAN MODE STDDEV MINIMUM MAXIMUM.", names=cols))
    return fmt.finish(parts, s.max_output_chars)


def descriptives(ds: Dataset, variables, s: Settings) -> str:
    cols = pick(ds, variables, s, numeric=True)
    rows = []
    for c in cols:
        x = ds.df[c].dropna()
        n = len(x)
        rows.append([fmt.var(ds, c), n, fmt.num(x.min(), 2), fmt.num(x.max(), 2),
                     fmt.num(x.mean(), 4), fmt.num(x.std(ddof=1), 5),
                     fmt.num(x.skew(), 3), fmt.num(_skew_se(n), 3),
                     fmt.num(x.kurt(), 3), fmt.num(_kurt_se(n), 3)])
    listwise = len(ds.df[cols].dropna())
    rows.append(["Valid N (listwise)", listwise, "", "", "", "", "", "", "", ""])
    return fmt.finish([
        fmt.header("Descriptive Statistics", ds),
        fmt.table(["Variable", "N", "Minimum", "Maximum", "Mean", "Std. Deviation",
                   "Skewness", "SE Skew", "Kurtosis", "SE Kurt"], rows),
        fmt.syntax(f"DESCRIPTIVES VARIABLES={' '.join(cols)}",
                   "  /STATISTICS=MEAN STDDEV MIN MAX SKEWNESS KURTOSIS.", names=cols),
    ], s.max_output_chars)


def crosstabs(ds: Dataset, row: str, column: str, percentages, s: Settings) -> str:
    r, c = pick(ds, [row, column], s, minimum=2)
    sub = ds.df[[r, c]].dropna()
    n = len(sub)
    _need(n, 2, "crosstabs")
    tab = pd.crosstab(sub[r], sub[c])
    if tab.shape[0] > 30 or tab.shape[1] > 30:
        raise SafetyError("Too many categories for a crosstab (30 per variable at most).")
    pct = set(percentages or [])
    rows = []
    for rv in tab.index:
        cells = []
        for cv in tab.columns:
            k = int(tab.loc[rv, cv])
            bits = [str(k)]
            if "row" in pct:
                bits.append(f"{100 * k / tab.loc[rv].sum():.1f}% row")
            if "column" in pct:
                bits.append(f"{100 * k / tab[cv].sum():.1f}% col")
            if "total" in pct:
                bits.append(f"{100 * k / n:.1f}% total")
            cells.append("<br>".join(bits))
        rows.append([fmt.vlabel(ds, r, rv), *cells, int(tab.loc[rv].sum())])
    rows.append(["**Total**", *[int(tab[cv].sum()) for cv in tab.columns], n])
    parts = [
        fmt.header("Crosstabs", ds),
        f"Valid cases: {n} of {len(ds.df)} ({len(ds.df) - n} missing).",
        f"### {fmt.var(ds, r)} × {fmt.var(ds, c)}",
        fmt.table([fmt.var(ds, r) + " \\ " + fmt.var(ds, c), *[fmt.vlabel(ds, c, v) for v in tab.columns], "Total"], rows),
    ]
    if min(tab.shape) >= 2:
        obs = tab.to_numpy(dtype=float)
        chi2, p, dof, exp = st.chi2_contingency(obs, correction=False)
        lr, lr_p, _, _ = st.chi2_contingency(obs, correction=False, lambda_="log-likelihood")
        rs = pd.to_numeric(sub[r], errors="coerce")
        cs = pd.to_numeric(sub[c], errors="coerce")
        if rs.isna().any():
            rs = sub[r].map({v: i for i, v in enumerate(tab.index)})
        if cs.isna().any():
            cs = sub[c].map({v: i for i, v in enumerate(tab.columns)})
        rr = np.corrcoef(rs.astype(float), cs.astype(float))[0, 1]
        lbl = (n - 1) * rr * rr
        test_rows = [["Pearson Chi-Square", fmt.num(chi2), dof, fmt.pval(p)]]
        if obs.shape == (2, 2):
            yc, yp, _, _ = st.chi2_contingency(obs, correction=True)
            test_rows.append(["Continuity Correction", fmt.num(yc), 1, fmt.pval(yp)])
        test_rows.append(["Likelihood Ratio", fmt.num(lr), dof, fmt.pval(lr_p)])
        if obs.shape == (2, 2):
            _, fp2 = st.fisher_exact(obs, alternative="two-sided")
            fp1 = min(st.fisher_exact(obs, alternative="less")[1], st.fisher_exact(obs, alternative="greater")[1])
            test_rows.append(["Fisher's Exact Test", "", "", f"{fmt.pval(fp2)} (exact 2-sided); {fmt.pval(fp1)} (exact 1-sided)"])
        test_rows.append(["Linear-by-Linear Association", fmt.num(lbl), 1, fmt.pval(st.chi2.sf(lbl, 1))])
        test_rows.append(["N of Valid Cases", n, "", ""])
        small = int((exp < 5).sum())
        parts += [
            "### Chi-Square Tests",
            fmt.table(["Test", "Value", "df", "Asymptotic Sig. (2-sided)"], test_rows),
            f"{small} cells ({100 * small / exp.size:.1f}%) have expected count less than 5. "
            f"The minimum expected count is {exp.min():.2f}.",
        ]
        k = min(obs.shape) - 1
        v = math.sqrt(chi2 / (n * k)) if k else float("nan")
        if obs.shape == (2, 2):
            a, b, c2, d = obs.ravel()
            den = math.sqrt((a + b) * (c2 + d) * (a + c2) * (b + d))
            phi = (a * d - b * c2) / den if den else float("nan")
        else:
            phi = math.sqrt(chi2 / n)
        parts += ["### Symmetric Measures",
                  fmt.table(["Measure", "Value", "Approx. Sig."],
                            [["Phi", fmt.num(phi), fmt.pval(p)], ["Cramér's V", fmt.num(v), fmt.pval(p)]])]
    cells = " ".join(x for x in ["COUNT", "ROW" if "row" in pct else "", "COLUMN" if "column" in pct else "", "TOTAL" if "total" in pct else ""] if x)
    parts.append(fmt.syntax(f"CROSSTABS /TABLES={r} BY {c}", "  /STATISTICS=CHISQ PHI", f"  /CELLS={cells}.", names=[r, c]))
    return fmt.finish(parts, s.max_output_chars)


# ── Means comparison ─────────────────────────────────────────────────────────

def t_test_one_sample(ds: Dataset, variables, test_value: float, s: Settings) -> str:
    cols = pick(ds, variables, s, numeric=True)
    stat_rows, test_rows = [], []
    for c in cols:
        x = ds.df[c].dropna().to_numpy(float)
        n = len(x)
        _need(n, 2, "a one-sample t-test")
        m, sd = x.mean(), x.std(ddof=1)
        se = sd / math.sqrt(n)
        t = (m - test_value) / se
        df = n - 1
        p2 = 2 * st.t.sf(abs(t), df)
        q = st.t.ppf(0.975, df)
        diff = m - test_value
        stat_rows.append([fmt.var(ds, c), n, fmt.num(m, 4), fmt.num(sd, 5), fmt.num(se, 5)])
        test_rows.append([fmt.var(ds, c), fmt.num(t), df, fmt.pval(p2 / 2), fmt.pval(p2),
                          fmt.num(diff, 5), fmt.num(diff - q * se, 4), fmt.num(diff + q * se, 4),
                          fmt.num(diff / sd, 3)])
    return fmt.finish([
        fmt.header(f"One-Sample t-test (test value = {test_value:g})", ds),
        "### One-Sample Statistics",
        fmt.table(["Variable", "N", "Mean", "Std. Deviation", "Std. Error Mean"], stat_rows),
        "### One-Sample Test",
        fmt.table(["Variable", "t", "df", "One-sided p", "Two-sided p", "Mean Difference",
                   "95% CI Lower", "95% CI Upper", "Cohen's d"], test_rows),
        fmt.syntax(f"T-TEST /TESTVAL={test_value:g}", f"  /VARIABLES={' '.join(cols)}.", names=cols),
    ], s.max_output_chars)


def t_test_independent(ds: Dataset, variables, group: str, g1, g2, s: Settings) -> str:
    cols = pick(ds, variables, s, numeric=True)
    (grp,) = pick(ds, [group], s)
    a_val, b_val = _two_groups(ds, grp, g1, g2)
    stat_rows, test_rows, eff_rows = [], [], []
    for c in cols:
        sub = ds.df[[c, grp]].dropna()
        x = sub.loc[sub[grp] == a_val, c].to_numpy(float)
        y = sub.loc[sub[grp] == b_val, c].to_numpy(float)
        n1, n2 = len(x), len(y)
        _need(min(n1, n2), 2, "each group of a t-test")
        m1, m2 = x.mean(), y.mean()
        v1, v2 = x.var(ddof=1), y.var(ddof=1)
        for lab, gv, n_, m_, v_ in ((fmt.vlabel(ds, grp, a_val), a_val, n1, m1, v1), (fmt.vlabel(ds, grp, b_val), b_val, n2, m2, v2)):
            stat_rows.append([fmt.var(ds, c), lab, n_, fmt.num(m_, 4), fmt.num(math.sqrt(v_), 5), fmt.num(math.sqrt(v_ / n_), 5)])
        lev_f, lev_p = st.levene(x, y, center="mean")
        diff = m1 - m2
        df_eq = n1 + n2 - 2
        sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / df_eq
        se_eq = math.sqrt(sp2 * (1 / n1 + 1 / n2))
        t_eq = diff / se_eq
        se_w = math.sqrt(v1 / n1 + v2 / n2)
        t_w = diff / se_w
        df_w = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        for label, t, df, se, lev in (("Equal variances assumed", t_eq, df_eq, se_eq, True),
                                      ("Equal variances not assumed", t_w, df_w, se_w, False)):
            p2 = 2 * st.t.sf(abs(t), df)
            q = st.t.ppf(0.975, df)
            test_rows.append([fmt.var(ds, c), label,
                              fmt.num(lev_f) if lev else "", fmt.pval(lev_p) if lev else "",
                              fmt.num(t), fmt.num(df, 3) if not lev else df, fmt.pval(p2 / 2), fmt.pval(p2),
                              fmt.num(diff, 5), fmt.num(se, 5), fmt.num(diff - q * se, 4), fmt.num(diff + q * se, 4)])
        d = diff / math.sqrt(sp2)
        g = d * (1 - 3 / (4 * (n1 + n2) - 9))
        eff_rows.append([fmt.var(ds, c), fmt.num(d), fmt.num(g)])
    gv = [fmt.num(v, 0) if _isnum(v) and float(v).is_integer() else str(v) for v in (a_val, b_val)]
    return fmt.finish([
        fmt.header("Independent-Samples t-test", ds),
        "### Group Statistics",
        fmt.table(["Variable", "Group", "N", "Mean", "Std. Deviation", "Std. Error Mean"], stat_rows),
        "### Independent Samples Test",
        fmt.table(["Variable", "", "Levene F", "Levene Sig.", "t", "df", "One-sided p", "Two-sided p",
                   "Mean Difference", "Std. Error Difference", "95% CI Lower", "95% CI Upper"], test_rows),
        "### Effect Sizes (pooled standard deviation)",
        fmt.table(["Variable", "Cohen's d", "Hedges' g"], eff_rows),
        "If Levene's test is significant (p < .05), read the 'Equal variances not assumed' row.",
        fmt.syntax(f"T-TEST GROUPS={grp}({gv[0]} {gv[1]})", f"  /VARIABLES={' '.join(cols)}.",
                   names=[*cols, grp]) if all(_isnum(v) for v in (a_val, b_val)) else "",
    ], s.max_output_chars)


def t_test_paired(ds: Dataset, pairs, s: Settings) -> str:
    if not pairs:
        raise SafetyError("Give at least one pair, such as [['pretest', 'posttest']].")
    if len(pairs) > 50:
        raise SafetyError("At most 50 pairs per call.")
    stat_rows, corr_rows, test_rows = [], [], []
    names = []
    for i, pair in enumerate(pairs, 1):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise SafetyError("Each pair must be two variable names.")
        a, b = pick(ds, pair, s, numeric=True, minimum=2)
        names += [a, b]
        sub = ds.df[[a, b]].dropna()
        n = len(sub)
        _need(n, 2, "a paired t-test")
        x, y = sub[a].to_numpy(float), sub[b].to_numpy(float)
        for v, arr in ((a, x), (b, y)):
            stat_rows.append([f"Pair {i}", fmt.var(ds, v), fmt.num(arr.mean(), 4), n,
                              fmt.num(arr.std(ddof=1), 5), fmt.num(arr.std(ddof=1) / math.sqrt(n), 5)])
        r, rp = st.pearsonr(x, y)
        corr_rows.append([f"Pair {i}", f"{fmt.var(ds, a)} & {fmt.var(ds, b)}", n, fmt.num(r), fmt.pval(rp / 2), fmt.pval(rp)])
        d = x - y
        md, sd = d.mean(), d.std(ddof=1)
        se = sd / math.sqrt(n)
        t = md / se
        p2 = 2 * st.t.sf(abs(t), n - 1)
        q = st.t.ppf(0.975, n - 1)
        test_rows.append([f"Pair {i}", f"{fmt.var(ds, a)} − {fmt.var(ds, b)}", fmt.num(md, 5), fmt.num(sd, 5),
                          fmt.num(se, 5), fmt.num(md - q * se, 5), fmt.num(md + q * se, 5),
                          fmt.num(t), n - 1, fmt.pval(p2 / 2), fmt.pval(p2), fmt.num(md / sd)])
    pairs_txt = " ".join(names[0::2]) + " WITH " + " ".join(names[1::2])
    return fmt.finish([
        fmt.header("Paired-Samples t-test", ds),
        "### Paired Samples Statistics",
        fmt.table(["Pair", "Variable", "Mean", "N", "Std. Deviation", "Std. Error Mean"], stat_rows),
        "### Paired Samples Correlations",
        fmt.table(["Pair", "Variables", "N", "Correlation", "One-sided p", "Two-sided p"], corr_rows),
        "### Paired Samples Test",
        fmt.table(["Pair", "Difference", "Mean", "Std. Deviation", "Std. Error Mean", "95% CI Lower",
                   "95% CI Upper", "t", "df", "One-sided p", "Two-sided p", "Cohen's d"], test_rows),
        fmt.syntax(f"T-TEST PAIRS={pairs_txt} (PAIRED).", names=names),
    ], s.max_output_chars)


def one_way_anova(ds: Dataset, dependent: str, factor: str, post_hoc: bool, s: Settings) -> str:
    y, f = pick(ds, [dependent], s, numeric=True)[0], pick(ds, [factor], s)[0]
    sub = ds.df[[y, f]].dropna()
    levels = sorted(sub[f].unique().tolist())
    if not 2 <= len(levels) <= 50:
        raise SafetyError("The factor needs between 2 and 50 groups.")
    groups = [sub.loc[sub[f] == lv, y].to_numpy(float) for lv in levels]
    if min(len(g) for g in groups) < 2:
        raise SafetyError("Every group needs at least 2 valid cases.")
    n, k = len(sub), len(levels)
    desc = []
    for lv, g in zip(levels, groups):
        se = g.std(ddof=1) / math.sqrt(len(g))
        q = st.t.ppf(0.975, len(g) - 1)
        desc.append([fmt.vlabel(ds, f, lv), len(g), fmt.num(g.mean(), 4), fmt.num(g.std(ddof=1), 5),
                     fmt.num(se, 5), fmt.num(g.mean() - q * se, 4), fmt.num(g.mean() + q * se, 4),
                     fmt.num(g.min(), 2), fmt.num(g.max(), 2)])
    allv = sub[y].to_numpy(float)
    desc.append(["**Total**", n, fmt.num(allv.mean(), 4), fmt.num(allv.std(ddof=1), 5), "", "", "",
                 fmt.num(allv.min(), 2), fmt.num(allv.max(), 2)])
    grand = allv.mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    dfb, dfw = k - 1, n - k
    F = (ssb / dfb) / (ssw / dfw)
    lev_f, lev_p = st.levene(*groups, center="mean")
    # Welch's F
    w = np.array([len(g) / g.var(ddof=1) for g in groups])
    means = np.array([g.mean() for g in groups])
    ns = np.array([len(g) for g in groups])
    mw = (w * means).sum() / w.sum()
    tmp = (((1 - w / w.sum()) ** 2) / (ns - 1)).sum()
    welch_f = ((w * (means - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) / (k * k - 1) * tmp)
    welch_df2 = (k * k - 1) / (3 * tmp)
    parts = [
        fmt.header("One-Way ANOVA", ds),
        f"### Descriptives: {fmt.var(ds, y)} by {fmt.var(ds, f)}",
        fmt.table(["Group", "N", "Mean", "Std. Deviation", "Std. Error", "95% CI Lower", "95% CI Upper", "Minimum", "Maximum"], desc),
        "### Test of Homogeneity of Variances (Levene, based on mean)",
        fmt.table(["Levene Statistic", "df1", "df2", "Sig."], [[fmt.num(lev_f), dfb, dfw, fmt.pval(lev_p)]]),
        "### ANOVA",
        fmt.table(["Source", "Sum of Squares", "df", "Mean Square", "F", "Sig."], [
            ["Between Groups", fmt.num(ssb), dfb, fmt.num(ssb / dfb), fmt.num(F), fmt.pval(st.f.sf(F, dfb, dfw))],
            ["Within Groups", fmt.num(ssw), dfw, fmt.num(ssw / dfw), "", ""],
            ["Total", fmt.num(ssb + ssw), n - 1, "", "", ""]]),
        f"Eta squared = {fmt.num(ssb / (ssb + ssw))}",
        "### Robust Test of Equality of Means (Welch)",
        fmt.table(["Statistic", "df1", "df2", "Sig."], [[fmt.num(welch_f), dfb, fmt.num(welch_df2, 3), fmt.pval(st.f.sf(welch_f, dfb, welch_df2))]]),
    ]
    if post_hoc and k > 2:
        res = st.tukey_hsd(*groups)
        ci = res.confidence_interval(0.95)
        rows = []
        for i in range(k):
            for j in range(k):
                if i != j:
                    rows.append([fmt.vlabel(ds, f, levels[i]), fmt.vlabel(ds, f, levels[j]),
                                 fmt.num(res.statistic[i, j], 5), fmt.pval(res.pvalue[i, j]),
                                 fmt.num(ci.low[i, j], 4), fmt.num(ci.high[i, j], 4)])
        parts += ["### Post Hoc Tests: Tukey HSD",
                  fmt.table(["(I) Group", "(J) Group", "Mean Difference (I-J)", "Sig.", "95% CI Lower", "95% CI Upper"], rows)]
    parts.append(fmt.syntax(f"ONEWAY {y} BY {f}", "  /STATISTICS=DESCRIPTIVES HOMOGENEITY WELCH" + ("\n  /POSTHOC=TUKEY ALPHA(0.05)." if post_hoc else "."), names=[y, f]))
    return fmt.finish(parts, s.max_output_chars)


def _sum_coded(col: pd.Series, levels: list) -> np.ndarray:
    """Deviation (sum-to-zero) coding, as SPSS uses for Type III sums of squares."""
    k = len(levels)
    out = np.zeros((len(col), k - 1))
    for j, lv in enumerate(levels[:-1]):
        out[:, j] = (col == lv).astype(float)
    out[(col == levels[-1]).to_numpy(), :] = -1.0
    return out


def general_linear_model(ds: Dataset, dependent: str, factors, covariates, s: Settings) -> str:
    """Univariate GLM (UNIANOVA) with full factorial design and Type III sums of squares."""
    import itertools
    import statsmodels.api as sm

    y = pick(ds, [dependent], s, numeric=True)[0]
    facs = pick(ds, factors, s)
    if len(facs) > 3:
        raise SafetyError("At most 3 factors.")
    covs = pick(ds, covariates or [], s, numeric=True, minimum=0)
    sub = ds.df[[y, *facs, *covs]].dropna()
    n = len(sub)
    levels = {f: sorted(sub[f].unique().tolist()) for f in facs}
    for f, lv in levels.items():
        if not 2 <= len(lv) <= 30:
            raise SafetyError(f"Factor '{f}' needs between 2 and 30 levels.")
    blocks: dict[str, np.ndarray] = {}
    base = {f: _sum_coded(sub[f], levels[f]) for f in facs}
    for r in range(1, len(facs) + 1):
        for combo in itertools.combinations(facs, r):
            mats = [base[f] for f in combo]
            m = mats[0]
            for other in mats[1:]:
                m = np.einsum("ij,ik->ijk", m, other).reshape(len(sub), -1)
            blocks[" * ".join(combo)] = m
    for c in covs:
        blocks[c] = sub[[c]].to_numpy(float)
    n_params = 1 + sum(b.shape[1] for b in blocks.values())
    if n_params > 500:
        raise SafetyError(f"This design needs {n_params} parameters (limit 500). Use fewer factors or fewer levels.")
    if n_params >= n:
        raise SafetyError(f"Not enough cases ({n}) for a design with {n_params} parameters.")
    yv = sub[y].to_numpy(float)
    X_full = np.column_stack([np.ones(n), *blocks.values()])
    full = sm.OLS(yv, X_full).fit()
    sse, dfe = full.ssr, full.df_resid
    if dfe <= 0:
        raise SafetyError("Not enough cases for this design.")
    mse = sse / dfe
    rows = []
    sst_c = ((yv - yv.mean()) ** 2).sum()
    ssm = sst_c - sse
    dfm = X_full.shape[1] - 1
    rows.append(["Corrected Model", fmt.num(ssm), dfm, fmt.num(ssm / dfm), fmt.num(ssm / dfm / mse), fmt.pval(st.f.sf(ssm / dfm / mse, dfm, dfe)), fmt.num(ssm / (ssm + sse))])
    no_int = sm.OLS(yv, X_full[:, 1:]).fit() if X_full.shape[1] > 1 else None
    ss_int = (no_int.ssr - sse) if no_int is not None else float("nan")
    rows.append(["Intercept", fmt.num(ss_int), 1, fmt.num(ss_int), fmt.num(ss_int / mse), fmt.pval(st.f.sf(ss_int / mse, 1, dfe)), fmt.num(ss_int / (ss_int + sse))])
    for name, block in blocks.items():
        others = [b for k_, b in blocks.items() if k_ != name]
        reduced = sm.OLS(yv, np.column_stack([np.ones(n), *others])).fit()
        ss = reduced.ssr - sse
        df_ = block.shape[1]
        Fv = ss / df_ / mse
        rows.append([fmt.var(ds, name) if name in ds.df.columns else name, fmt.num(ss), df_, fmt.num(ss / df_), fmt.num(Fv), fmt.pval(st.f.sf(Fv, df_, dfe)), fmt.num(ss / (ss + sse))])
    rows.append(["Error", fmt.num(sse), int(dfe), fmt.num(mse), "", "", ""])
    rows.append(["Total", fmt.num((yv ** 2).sum()), n, "", "", "", ""])
    rows.append(["Corrected Total", fmt.num(sst_c), n - 1, "", "", "", ""])
    r2 = ssm / sst_c
    adj = 1 - (1 - r2) * (n - 1) / dfe
    desc_rows = []
    for keys, g in sub.groupby(facs, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        desc_rows.append([*[fmt.vlabel(ds, f, k_) for f, k_ in zip(facs, keys)], fmt.num(g[y].mean(), 4), fmt.num(g[y].std(ddof=1), 5), len(g)])
    design = " ".join(blocks.keys())
    return fmt.finish([
        fmt.header("Univariate General Linear Model (Type III)", ds),
        f"### Descriptive Statistics: {fmt.var(ds, y)}",
        fmt.table([*[fmt.var(ds, f) for f in facs], "Mean", "Std. Deviation", "N"], desc_rows),
        "### Tests of Between-Subjects Effects",
        fmt.table(["Source", "Type III Sum of Squares", "df", "Mean Square", "F", "Sig.", "Partial Eta Squared"], rows),
        f"R Squared = {fmt.num(r2)} (Adjusted R Squared = {fmt.num(adj)})",
        fmt.syntax(f"UNIANOVA {y} BY {' '.join(facs)}" + (f" WITH {' '.join(covs)}" if covs else ""),
                   "  /METHOD=SSTYPE(3)", "  /PRINT=DESCRIPTIVE ETASQ", f"  /DESIGN={design}.", names=[y, *facs, *covs]),
    ], s.max_output_chars)


# ── Correlation and regression ───────────────────────────────────────────────

def correlations(ds: Dataset, variables, method: str, s: Settings) -> str:
    cols = pick(ds, variables, s, numeric=True, minimum=2)
    if len(cols) > 30:
        raise SafetyError("At most 30 variables in a correlation matrix.")
    fn = {"pearson": st.pearsonr, "spearman": st.spearmanr, "kendall": st.kendalltau}[method]
    rows = []
    matrix = [[""] * len(cols) for _ in cols]
    for i, a in enumerate(cols):
        matrix[i][i] = "1"
        for j in range(i + 1, len(cols)):
            b = cols[j]
            sub = ds.df[[a, b]].dropna()
            n = len(sub)
            if n < 3:
                r, p = float("nan"), float("nan")
            else:
                res = fn(sub[a].to_numpy(float), sub[b].to_numpy(float))
                r, p = float(res[0]), float(res[1])
            star = "**" if p < 0.01 else ("*" if p < 0.05 else "")
            matrix[i][j] = matrix[j][i] = fmt.num(r) + star
            rows.append([fmt.var(ds, a), fmt.var(ds, b), fmt.num(r), fmt.pval(p), n])
    label = {"pearson": "Pearson r", "spearman": "Spearman's rho", "kendall": "Kendall's tau-b"}[method]
    return fmt.finish([
        fmt.header(f"Correlations ({label}, pairwise deletion)", ds),
        fmt.table(["", *cols], [[c, *matrix[i]] for i, c in enumerate(cols)]),
        "\\*\\* p < .01, \\* p < .05 (2-tailed)",
        "### Details",
        fmt.table(["Variable 1", "Variable 2", label, "Sig. (2-tailed)", "N"], rows),
        fmt.syntax(f"CORRELATIONS /VARIABLES={' '.join(cols)}", "  /PRINT=TWOTAIL NOSIG.", names=cols)
        if method == "pearson" else fmt.syntax(f"NONPAR CORR /VARIABLES={' '.join(cols)}", f"  /PRINT={'SPEARMAN' if method == 'spearman' else 'KENDALL'} TWOTAIL NOSIG.", names=cols),
    ], s.max_output_chars)


def linear_regression(ds: Dataset, dependent: str, predictors, s: Settings) -> str:
    import statsmodels.api as sm
    from statsmodels.stats.stattools import durbin_watson

    y = pick(ds, [dependent], s, numeric=True)[0]
    xs = pick(ds, predictors, s, numeric=True)
    if y in xs:
        raise SafetyError("The dependent variable can't also be a predictor.")
    sub = ds.df[[y, *xs]].dropna()
    n, k = len(sub), len(xs)
    _need(n, k + 2, "this regression")
    Y = sub[y].to_numpy(float)
    X = sm.add_constant(sub[xs].to_numpy(float), has_constant="add")
    fit = sm.OLS(Y, X).fit()
    ci = fit.conf_int(0.05)
    sdy = Y.std(ddof=1)
    coef_rows = [["(Constant)", fmt.num(fit.params[0], 5), fmt.num(fit.bse[0], 5), "", fmt.num(fit.tvalues[0]), fmt.pval(fit.pvalues[0]), fmt.num(ci[0][0], 4), fmt.num(ci[0][1], 4), "", ""]]
    for i, x in enumerate(xs, 1):
        others = [j for j in range(1, k + 1) if j != i]
        if others:
            aux = sm.OLS(X[:, i], X[:, [0, *others]]).fit()
            tol = 1 - aux.rsquared
        else:
            tol = 1.0
        beta = fit.params[i] * X[:, i].std(ddof=1) / sdy
        coef_rows.append([fmt.var(ds, x), fmt.num(fit.params[i], 5), fmt.num(fit.bse[i], 5), fmt.num(beta),
                          fmt.num(fit.tvalues[i]), fmt.pval(fit.pvalues[i]), fmt.num(ci[i][0], 4), fmt.num(ci[i][1], 4),
                          fmt.num(tol), fmt.num(1 / tol if tol > 0 else float("inf"))])
    ssr, sse = fit.ess, fit.ssr
    return fmt.finish([
        fmt.header(f"Linear Regression: {fmt.var(ds, y)}", ds),
        f"Cases used (listwise): {n} of {len(ds.df)}.",
        "### Model Summary",
        fmt.table(["R", "R Square", "Adjusted R Square", "Std. Error of the Estimate", "Durbin-Watson"],
                  [[fmt.num(math.sqrt(max(fit.rsquared, 0))), fmt.num(fit.rsquared), fmt.num(fit.rsquared_adj),
                    fmt.num(math.sqrt(fit.mse_resid), 5), fmt.num(durbin_watson(fit.resid))]]),
        "### ANOVA",
        fmt.table(["Source", "Sum of Squares", "df", "Mean Square", "F", "Sig."], [
            ["Regression", fmt.num(ssr), k, fmt.num(ssr / k), fmt.num(fit.fvalue), fmt.pval(fit.f_pvalue)],
            ["Residual", fmt.num(sse), n - k - 1, fmt.num(sse / (n - k - 1)), "", ""],
            ["Total", fmt.num(ssr + sse), n - 1, "", "", ""]]),
        "### Coefficients",
        fmt.table(["Predictor", "B", "Std. Error", "Beta", "t", "Sig.", "95% CI Lower", "95% CI Upper", "Tolerance", "VIF"], coef_rows),
        "Categorical predictors with more than two groups must be dummy-coded first (recode_values can help).",
        fmt.syntax("REGRESSION", "  /STATISTICS=COEFF OUTS CI(95) R ANOVA COLLIN TOL", f"  /DEPENDENT={y}",
                   f"  /METHOD=ENTER {' '.join(xs)}", "  /RESIDUALS=DURBIN.", names=[y, *xs]),
    ], s.max_output_chars)


def logistic_regression(ds: Dataset, dependent: str, predictors, s: Settings) -> str:
    import statsmodels.api as sm

    y = pick(ds, [dependent], s)[0]
    xs = pick(ds, predictors, s, numeric=True)
    if y in xs:
        raise SafetyError("The dependent variable can't also be a predictor.")
    sub = ds.df[[y, *xs]].dropna()
    vals = sorted(sub[y].unique().tolist())
    if len(vals) != 2:
        raise SafetyError(f"Binary logistic regression needs a dependent variable with exactly 2 values ('{y}' has {len(vals)}).")
    n, k = len(sub), len(xs)
    _need(n, k + 2, "this logistic regression")
    Y = (sub[y] == vals[1]).to_numpy(float)
    X = sm.add_constant(sub[xs].to_numpy(float), has_constant="add")
    try:
        fit = sm.Logit(Y, X).fit(disp=0, maxiter=100)
    except Exception as exc:
        raise SafetyError(f"The model could not be estimated ({type(exc).__name__}); check for perfect separation or constant predictors.") from None
    ll, ll0 = fit.llf, fit.llnull
    chi = 2 * (ll - ll0)
    cs = 1 - math.exp(2 * (ll0 - ll) / n)
    nk = cs / (1 - math.exp(2 * ll0 / n))
    pred = (fit.predict(X) >= 0.5).astype(float)
    cls = []
    for obs in (0.0, 1.0):
        mask = Y == obs
        n0, n1 = int(((pred == 0) & mask).sum()), int(((pred == 1) & mask).sum())
        tot = n0 + n1
        cls.append([fmt.vlabel(ds, y, vals[int(obs)]), n0, n1, fmt.num(100 * (n1 if obs else n0) / tot if tot else float("nan"), 1)])
    cls.append(["Overall Percentage", "", "", fmt.num(100 * (pred == Y).mean(), 1)])
    ci = fit.conf_int(0.05)
    rows = []
    for i, name in enumerate([*xs, "Constant"]):
        j = i + 1 if name != "Constant" else 0
        b, se = fit.params[j], fit.bse[j]
        wald = (b / se) ** 2
        rows.append([fmt.var(ds, name) if name != "Constant" else "Constant", fmt.num(b), fmt.num(se), fmt.num(wald), 1,
                     fmt.pval(st.chi2.sf(wald, 1)), fmt.num(math.exp(b)),
                     fmt.num(math.exp(ci[j][0])) if name != "Constant" else "", fmt.num(math.exp(ci[j][1])) if name != "Constant" else ""])
    return fmt.finish([
        fmt.header(f"Binary Logistic Regression: {fmt.var(ds, y)}", ds),
        f"Cases used (listwise): {n} of {len(ds.df)}. Modelled outcome: {fmt.vlabel(ds, y, vals[1])} (coded 1); "
        f"reference: {fmt.vlabel(ds, y, vals[0])} (coded 0).",
        "### Omnibus Test of Model Coefficients",
        fmt.table(["", "Chi-square", "df", "Sig."], [["Model", fmt.num(chi), k, fmt.pval(st.chi2.sf(chi, k))]]),
        "### Model Summary",
        fmt.table(["-2 Log likelihood", "Cox & Snell R Square", "Nagelkerke R Square"], [[fmt.num(-2 * ll), fmt.num(cs), fmt.num(nk)]]),
        "### Classification Table (cut value .500)",
        fmt.table(["Observed", f"Predicted {fmt.vlabel(ds, y, vals[0])}", f"Predicted {fmt.vlabel(ds, y, vals[1])}", "Percentage Correct"], cls),
        "### Variables in the Equation",
        fmt.table(["", "B", "S.E.", "Wald", "df", "Sig.", "Exp(B)", "95% CI Exp(B) Lower", "95% CI Exp(B) Upper"], rows),
        fmt.syntax(f"LOGISTIC REGRESSION VARIABLES={y}", f"  /METHOD=ENTER {' '.join(xs)}", "  /PRINT=CI(95).", names=[y, *xs]),
    ], s.max_output_chars)


# ── Nonparametric ────────────────────────────────────────────────────────────

def _tie_sum(values: np.ndarray) -> float:
    _, counts = np.unique(values, return_counts=True)
    return float(((counts ** 3) - counts).sum())


def mann_whitney(ds: Dataset, variable: str, group: str, g1, g2, s: Settings) -> str:
    v = pick(ds, [variable], s, numeric=True)[0]
    grp = pick(ds, [group], s)[0]
    a_val, b_val = _two_groups(ds, grp, g1, g2)
    sub = ds.df[[v, grp]].dropna()
    sub = sub[(sub[grp] == a_val) | (sub[grp] == b_val)]
    x = sub.loc[sub[grp] == a_val, v].to_numpy(float)
    y = sub.loc[sub[grp] == b_val, v].to_numpy(float)
    n1, n2 = len(x), len(y)
    _need(min(n1, n2), 1, "each group")
    allv = np.concatenate([x, y])
    ranks = st.rankdata(allv)
    r1, r2 = ranks[:n1].sum(), ranks[n1:].sum()
    u1 = r1 - n1 * (n1 + 1) / 2
    u2 = r2 - n2 * (n2 + 1) / 2
    U = min(u1, u2)
    W = r1 if r1 / n1 < r2 / n2 else r2
    N = n1 + n2
    sd = math.sqrt(n1 * n2 / 12 * ((N + 1) - _tie_sum(allv) / (N * (N - 1))))
    z = (U - n1 * n2 / 2) / sd if sd else float("nan")
    p = 2 * st.norm.sf(abs(z))
    return fmt.finish([
        fmt.header("Mann-Whitney U Test", ds),
        "### Ranks",
        fmt.table(["Group", "N", "Mean Rank", "Sum of Ranks"], [
            [fmt.vlabel(ds, grp, a_val), n1, fmt.num(r1 / n1, 2), fmt.num(r1, 2)],
            [fmt.vlabel(ds, grp, b_val), n2, fmt.num(r2 / n2, 2), fmt.num(r2, 2)],
            ["Total", N, "", ""]]),
        f"### Test Statistics: {fmt.var(ds, v)}",
        fmt.table(["Statistic", "Value"], [["Mann-Whitney U", fmt.num(U)], ["Wilcoxon W", fmt.num(W)], ["Z", fmt.num(z)],
                                           ["Asymp. Sig. (2-tailed)", fmt.pval(p)], ["Effect size r = |Z|/√N", fmt.num(abs(z) / math.sqrt(N))]]),
        fmt.syntax(f"NPAR TESTS /M-W={v} BY {grp}({fmt.num(a_val, 0)} {fmt.num(b_val, 0)}).", names=[v, grp])
        if all(_isnum(t) and float(t).is_integer() for t in (a_val, b_val)) else "",
    ], s.max_output_chars)


def wilcoxon(ds: Dataset, pairs, s: Settings) -> str:
    if not pairs or len(pairs) > 50:
        raise SafetyError("Give between 1 and 50 pairs, such as [['pretest', 'posttest']].")
    parts = [fmt.header("Wilcoxon Signed Ranks Test", ds)]
    names = []
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise SafetyError("Each pair must be two variable names.")
        a, b = pick(ds, pair, s, numeric=True, minimum=2)
        names += [a, b]
        sub = ds.df[[a, b]].dropna()
        d = (sub[b] - sub[a]).to_numpy(float)  # SPSS: second minus first
        ties = int((d == 0).sum())
        nz = d[d != 0]
        n = len(nz)
        _need(n, 1, "a Wilcoxon test (all differences are zero)")
        ranks = st.rankdata(np.abs(nz))
        neg, pos = ranks[nz < 0], ranks[nz > 0]
        T = min(neg.sum(), pos.sum())
        based = "negative" if neg.sum() <= pos.sum() else "positive"
        sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - _tie_sum(np.abs(nz)) / 48)
        z = (T - n * (n + 1) / 4) / sd if sd else float("nan")
        p = 2 * st.norm.sf(abs(z))
        parts += [
            f"### {fmt.var(ds, b)} − {fmt.var(ds, a)}",
            fmt.table(["Ranks", "N", "Mean Rank", "Sum of Ranks"], [
                [f"Negative Ranks ({b} < {a})", len(neg), fmt.num(neg.mean() if len(neg) else float("nan"), 2), fmt.num(neg.sum(), 2)],
                [f"Positive Ranks ({b} > {a})", len(pos), fmt.num(pos.mean() if len(pos) else float("nan"), 2), fmt.num(pos.sum(), 2)],
                ["Ties", ties, "", ""], ["Total", len(sub), "", ""]]),
            fmt.table(["Statistic", "Value"], [[f"Z (based on {based} ranks)", fmt.num(-abs(z))],
                                               ["Asymp. Sig. (2-tailed)", fmt.pval(p)],
                                               ["Effect size r = |Z|/√N", fmt.num(abs(z) / math.sqrt(len(sub)))]]),
        ]
    parts.append(fmt.syntax(f"NPAR TESTS /WILCOXON={' '.join(names[0::2])} WITH {' '.join(names[1::2])} (PAIRED).", names=names))
    return fmt.finish(parts, s.max_output_chars)


def kruskal_wallis(ds: Dataset, variable: str, group: str, s: Settings) -> str:
    v = pick(ds, [variable], s, numeric=True)[0]
    grp = pick(ds, [group], s)[0]
    sub = ds.df[[v, grp]].dropna()
    levels = sorted(sub[grp].unique().tolist())
    if not 2 <= len(levels) <= 50:
        raise SafetyError("The grouping variable needs between 2 and 50 groups.")
    ranks = pd.Series(st.rankdata(sub[v].to_numpy(float)), index=sub.index)
    rows = [[fmt.vlabel(ds, grp, lv), int((sub[grp] == lv).sum()), fmt.num(ranks[sub[grp] == lv].mean(), 2)] for lv in levels]
    rows.append(["Total", len(sub), ""])
    H, p = st.kruskal(*[sub.loc[sub[grp] == lv, v].to_numpy(float) for lv in levels])
    k, N = len(levels), len(sub)
    return fmt.finish([
        fmt.header("Kruskal-Wallis Test", ds),
        f"### Ranks: {fmt.var(ds, v)}",
        fmt.table(["Group", "N", "Mean Rank"], rows),
        fmt.table(["Statistic", "Value"], [["Kruskal-Wallis H", fmt.num(H)], ["df", k - 1], ["Asymp. Sig.", fmt.pval(p)],
                                           ["Effect size ε² = H/(N−1)", fmt.num(H / (N - 1))]]),
        fmt.syntax(f"NPAR TESTS /K-W={v} BY {grp}({fmt.num(min(levels), 0)} {fmt.num(max(levels), 0)}).", names=[v, grp])
        if all(_isnum(t) and float(t).is_integer() for t in levels) else "",
    ], s.max_output_chars)


def friedman(ds: Dataset, variables, s: Settings) -> str:
    cols = pick(ds, variables, s, numeric=True, minimum=3)
    sub = ds.df[cols].dropna()
    _need(len(sub), 2, "a Friedman test")
    chi, p = st.friedmanchisquare(*[sub[c].to_numpy(float) for c in cols])
    rank_means = sub.rank(axis=1).mean()
    n, k = len(sub), len(cols)
    return fmt.finish([
        fmt.header("Friedman Test", ds),
        fmt.table(["Variable", "Mean Rank"], [[fmt.var(ds, c), fmt.num(rank_means[c], 2)] for c in cols]),
        fmt.table(["Statistic", "Value"], [["N", n], ["Chi-Square", fmt.num(chi)], ["df", k - 1], ["Asymp. Sig.", fmt.pval(p)],
                                           ["Kendall's W", fmt.num(chi / (n * (k - 1)))]]),
        fmt.syntax(f"NPAR TESTS /FRIEDMAN={' '.join(cols)}.", names=cols),
    ], s.max_output_chars)


def normality(ds: Dataset, variables, s: Settings) -> str:
    from statsmodels.stats.diagnostic import lilliefors

    cols = pick(ds, variables, s, numeric=True)
    rows = []
    for c in cols:
        x = ds.df[c].dropna().to_numpy(float)
        n = len(x)
        _need(n, 4, "normality tests")
        ks, ksp = lilliefors(x, dist="norm", pvalmethod="approx")  # Dallal-Wilkinson, as SPSS
        ks_txt = ".200 (lower bound)" if ksp >= 0.2 else fmt.pval(ksp)
        if n <= 5000:
            sw, swp = st.shapiro(x)
            sw_txt, swp_txt = fmt.num(sw), fmt.pval(swp)
        else:
            sw_txt, swp_txt = "n > 5000", ""
        rows.append([fmt.var(ds, c), fmt.num(ks), n, ks_txt, sw_txt, n, swp_txt,
                     fmt.num(pd.Series(x).skew()), fmt.num(pd.Series(x).kurt())])
    return fmt.finish([
        fmt.header("Tests of Normality", ds),
        fmt.table(["Variable", "Kolmogorov-Smirnov Statistic", "df", "Sig. (Lilliefors)", "Shapiro-Wilk Statistic", "df", "Sig.", "Skewness", "Kurtosis"], rows),
        "p < .05 suggests the data are not normally distributed. With large samples these tests flag tiny departures, so also check skewness, kurtosis and a Q-Q plot.",
        fmt.syntax(f"EXAMINE VARIABLES={' '.join(cols)}", "  /PLOT NPPLOT", "  /STATISTICS DESCRIPTIVES.", names=cols),
    ], s.max_output_chars)


# ── Scales and factors ───────────────────────────────────────────────────────

def _alpha(m: np.ndarray) -> float:
    k = m.shape[1]
    if k < 2:
        return float("nan")
    total_var = m.sum(axis=1).var(ddof=1)
    return k / (k - 1) * (1 - m.var(axis=0, ddof=1).sum() / total_var) if total_var else float("nan")


def reliability(ds: Dataset, items, s: Settings, scale_name: str = "Scale",
                statistics=("descriptive", "scale", "corr")) -> str:
    from . import spss_syntax

    cols = pick(ds, items, s, numeric=True, minimum=2)
    want = set(statistics or ())
    if want - set(spss_syntax.RELIABILITY_STATS):
        raise SafetyError("statistics can include: descriptive, scale, corr.")
    sub = ds.df[cols].dropna()
    n, k = len(sub), len(cols)
    _need(n, 3, "reliability analysis")
    m = sub.to_numpy(float)
    alpha = _alpha(m)
    R = np.corrcoef(m, rowvar=False)
    rbar = (R.sum() - k) / (k * (k - 1))
    std_alpha = k * rbar / (1 + (k - 1) * rbar)
    try:
        smc = 1 - 1 / np.diag(np.linalg.inv(R))
    except np.linalg.LinAlgError:
        smc = np.full(k, np.nan)
    total = m.sum(axis=1)
    item_rows, stat_rows = [], []
    for j, c in enumerate(cols):
        rest = total - m[:, j]
        others = np.delete(m, j, axis=1)
        row = [fmt.var(ds, c), fmt.num(rest.mean(), 4), fmt.num(rest.var(ddof=1), 3),
               fmt.num(np.corrcoef(m[:, j], rest)[0, 1])]
        if "corr" in want:
            row.append(fmt.num(smc[j]))
        row.append(fmt.num(_alpha(others)))
        item_rows.append(row)
        stat_rows.append([fmt.var(ds, c), fmt.num(m[:, j].mean(), 4), fmt.num(m[:, j].std(ddof=1), 5), n])
    parts = [
        fmt.header(f"Reliability Analysis: {clean_text(scale_name, 60)}", ds),
        f"Cases: {n} valid, {len(ds.df) - n} excluded (listwise deletion).",
        "### Reliability Statistics",
        fmt.table(["Cronbach's Alpha", "Alpha Based on Standardized Items", "N of Items"], [[fmt.num(alpha), fmt.num(std_alpha), k]]),
    ]
    if "descriptive" in want:
        parts += ["### Item Statistics", fmt.table(["Item", "Mean", "Std. Deviation", "N"], stat_rows)]
    if "corr" in want:
        parts += ["### Inter-Item Correlation Matrix",
                  fmt.table(["", *[clean_text(c, 64) for c in cols]],
                            [[clean_text(c, 64), *[fmt.num(v) for v in R[i]]] for i, c in enumerate(cols)])]
    head = ["Item", "Scale Mean if Item Deleted", "Scale Variance if Item Deleted", "Corrected Item-Total Correlation"]
    if "corr" in want:
        head.append("Squared Multiple Correlation")
    head.append("Cronbach's Alpha if Item Deleted")
    parts += ["### Item-Total Statistics", fmt.table(head, item_rows)]
    if "scale" in want:
        parts += ["### Scale Statistics",
                  fmt.table(["Mean", "Variance", "Std. Deviation", "N of Items"],
                            [[fmt.num(total.mean(), 4), fmt.num(total.var(ddof=1), 3), fmt.num(total.std(ddof=1), 5), k]])]
    if alpha < 0:
        parts.append("**Alpha is negative**: the items have a negative average covariance. "
                     "Some items are probably reverse-worded; reverse-code them (reverse_code) and run this again.")
    try:
        lines = spss_syntax.reliability(cols, scale_name, sorted(want, key=spss_syntax.RELIABILITY_STATS.index))
        parts.append("Equivalent SPSS syntax (to reproduce in SPSS):\n```\n" + "\n".join(lines) + "\n```")
    except SafetyError:
        pass
    return fmt.finish(parts, s.max_output_chars)


def _varimax(L: np.ndarray, max_iter: int = 100, tol: float = 1e-6) -> np.ndarray:
    """Varimax rotation with Kaiser normalization, as SPSS does."""
    h = np.sqrt((L ** 2).sum(axis=1))
    h[h == 0] = 1
    A = L / h[:, None]
    p, m = A.shape
    R = np.eye(m)
    d = 0.0
    for _ in range(max_iter):
        B = A @ R
        u, sv, vt = np.linalg.svd(A.T @ (B ** 3 - B @ np.diag((B ** 2).sum(axis=0)) / p))
        R = u @ vt
        d_new = sv.sum()
        if d and d_new < d * (1 + tol):
            break
        d = d_new
    return (A @ R) * h[:, None]


def factor_analysis(ds: Dataset, variables, n_factors: int | None, rotation: str, s: Settings) -> str:
    cols = pick(ds, variables, s, numeric=True, minimum=3)
    sub = ds.df[cols].dropna()
    n, p = len(sub), len(cols)
    _need(n, p + 1, "factor analysis")
    R = np.corrcoef(sub.to_numpy(float), rowvar=False)
    try:
        inv = np.linalg.inv(R)
    except np.linalg.LinAlgError:
        raise SafetyError("The correlation matrix is singular (some variables are perfectly related).") from None
    partial = -inv / np.sqrt(np.outer(np.diag(inv), np.diag(inv)))
    off = ~np.eye(p, dtype=bool)
    kmo = (R[off] ** 2).sum() / ((R[off] ** 2).sum() + (partial[off] ** 2).sum())
    sign, logdet = np.linalg.slogdet(R)
    bart = -(n - 1 - (2 * p + 5) / 6) * logdet
    bdf = p * (p - 1) // 2
    vals, vecs = np.linalg.eigh(R)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    m = int(n_factors) if n_factors else int((vals > 1).sum())
    m = max(1, min(m, p))
    L = vecs[:, :m] * np.sqrt(vals[:m])
    for j in range(m):
        if L[:, j].sum() < 0:
            L[:, j] *= -1
    comm = (L ** 2).sum(axis=1)
    cum = 0.0
    var_rows = []
    for i, ev in enumerate(vals):
        pct = 100 * ev / p
        cum += pct
        var_rows.append([i + 1, fmt.num(ev), fmt.num(pct), fmt.num(cum)])
    parts = [
        fmt.header("Factor Analysis (Principal Components)", ds),
        f"Cases used (listwise): {n}.",
        fmt.table(["KMO Measure of Sampling Adequacy", "Bartlett's Approx. Chi-Square", "df", "Sig."],
                  [[fmt.num(kmo), fmt.num(bart), bdf, fmt.pval(st.chi2.sf(bart, bdf))]]),
        "### Communalities (Extraction)",
        fmt.table(["Variable", "Initial", "Extraction"], [[fmt.var(ds, c), "1.000", fmt.num(h)] for c, h in zip(cols, comm)]),
        "### Total Variance Explained",
        fmt.table(["Component", "Eigenvalue", "% of Variance", "Cumulative %"], var_rows),
        f"{m} component(s) extracted" + (" (eigenvalue > 1)." if not n_factors else "."),
        "### Component Matrix",
        fmt.table(["Variable", *[str(j + 1) for j in range(m)]], [[fmt.var(ds, c), *[fmt.num(v) for v in L[i]]] for i, c in enumerate(cols)]),
    ]
    if rotation == "varimax" and m > 1:
        Lr = _varimax(L)
        for j in range(m):
            if Lr[:, j].sum() < 0:
                Lr[:, j] *= -1
        parts += ["### Rotated Component Matrix (Varimax with Kaiser Normalization)",
                  fmt.table(["Variable", *[str(j + 1) for j in range(m)]], [[fmt.var(ds, c), *[fmt.num(v) for v in Lr[i]]] for i, c in enumerate(cols)])]
    parts.append(fmt.syntax(f"FACTOR /VARIABLES={' '.join(cols)}", "  /PRINT=INITIAL KMO EXTRACTION ROTATION",
                            f"  /CRITERIA={'FACTORS(' + str(m) + ')' if n_factors else 'MINEIGEN(1)'}",
                            "  /EXTRACTION=PC", f"  /ROTATION={'VARIMAX' if rotation == 'varimax' else 'NOROTATE'}.", names=cols))
    return fmt.finish(parts, s.max_output_chars)
