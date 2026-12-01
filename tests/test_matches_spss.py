"""Results must match IBM SPSS Statistics output for the same data.

Expected numbers are copied from real SPSS output (see fixtures/NOTICE.md).
"""

import re

from spss_mcp import stats
from spss_mcp.data import load


def has(text: str, *numbers: str) -> None:
    for n in numbers:
        assert re.search(rf"(?<![\d.]){re.escape(n)}(?!\d)", text), f"{n} not found in output:\n{text}"


def test_paired_t_test(settings):
    out = stats.t_test_paired(load("experiment_study.sav", settings), [["pretest", "posttest"]], settings)
    has(out, "61.1417", "71.0250", "11.79039", "13.43297", "0.784", "-9.88333", "8.43481",
        "-11.40799", "-8.35868", "-12.836", "119")


def test_wilcoxon(settings):
    out = stats.wilcoxon(load("experiment_study.sav", settings), [["pretest", "posttest"]], settings)
    has(out, "16", "17.84", "285.50", "101", "65.52", "6617.50", "-8.614")


def test_mann_whitney(settings):
    out = stats.mann_whitney(load("experiment_study.sav", settings), "posttest", "group", 1, 2, settings)
    has(out, "57", "72.90", "4155.50", "63", "49.28", "3104.50", "1088.500", "3104.500", "-3.717")


def test_crosstabs_chi_square(settings):
    out = stats.crosstabs(load("survey_study.sav", settings), "gender", "major", None, settings)
    has(out, "0.605", ".739", "0.608", ".738", "0.597", ".440", "20.01", "113", "87")


def test_kruskal_wallis(settings):
    out = stats.kruskal_wallis(load("survey_study.sav", settings), "engagement_total", "major", settings)
    has(out, "96.24", "104.22", "101.93", "0.775", ".679")


def test_reliability(settings):
    out = stats.reliability(load("survey_study.sav", settings), ["q1", "q2", "q3", "q4"], settings)
    has(out, "-0.156", "9.0700", "2.065", "0.036", "-0.332", "-0.079", "-0.014", "-0.063", "-0.111", "-0.088")


def test_normality(settings):
    out = stats.normality(load("survey_study.sav", settings), ["engagement_total"], settings)
    has(out, "0.073", ".012", "0.988", ".101")


def test_logistic_regression(settings):
    out = stats.logistic_regression(load("survival_study.sav", settings), "status", ["treatment", "time"], settings)
    has(out, "147.124", "0.182", ".913", "0.001", "0.002", "0.187", "0.462", "0.163", ".686", "1.205",
        "0.006", "0.019", "0.091", "1.065", "0.870", "1.501", "2.902", "80.7")


def test_glm_type_iii(settings):
    out = stats.general_linear_model(load("survey_study.sav", settings), "engagement_total", ["gender", "major"], None, settings)
    has(out, "17.209", "261811.588", "27583.264", "3.245", "0.342", ".559", "5.139", "0.271", ".763",
        "5.945", "0.313", ".731", "1841.386", "9.492", "287551.000", "1858.595", "0.009", "-0.016")


def test_factor_analysis(settings):
    out = stats.factor_analysis(load("survey_study.sav", settings), [f"q{i}" for i in range(1, 13)], None, "none", settings)
    has(out, "0.504", "64.684", "66", ".523", "1.454", "12.119", "6 component(s)",
        "0.486", "0.472", "0.596", "0.617", "0.380", "0.687", "0.615", "0.732", "0.543", "0.569", "0.750", "0.734")
    # Loadings match SPSS up to the sign of each column (sign is arbitrary in PCA).
    for v in ("0.462", "0.141", "0.391", "0.449", "0.512", "0.710", "0.611"):
        assert v in out


def test_descriptives_and_frequencies_run(settings):
    ds = load("experiment_study.sav", settings)
    has(stats.descriptives(ds, ["pretest", "posttest"], settings), "61.1417", "11.79039", "120")
    assert "Cumulative Percent" in stats.frequencies(ds, ["group"], settings)


def test_independent_t_and_anova_agree(settings):
    """With two groups, ANOVA F must equal t squared (internal consistency)."""
    ds = load("experiment_study.sav", settings)
    t_out = stats.t_test_independent(ds, ["posttest"], "group", None, None, settings)
    a_out = stats.one_way_anova(ds, "posttest", "group", False, settings)
    t = float(re.search(r"Equal variances assumed \| [\d.]* \| [\d.<> ]* \| (-?[\d.]+)", t_out).group(1))
    f = float(re.search(r"Between Groups \| [\d.]+ \| 1 \| [\d.]+ \| ([\d.]+)", a_out).group(1))
    assert abs(t * t - f) < 0.01


def test_correlations_and_regression_run(settings):
    ds = load("survey_study.sav", settings)
    c = stats.correlations(ds, ["cognitive", "affective", "behavioral"], "pearson", settings)
    assert "Pearson r" in c
    r = stats.linear_regression(ds, "engagement_total", ["cognitive", "affective"], settings)
    assert "VIF" in r and "Durbin-Watson" in r
    assert "Kendall's W" in stats.friedman(ds, ["q1", "q2", "q3"], settings)
