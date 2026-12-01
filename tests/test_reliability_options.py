import numpy as np

from spss_mcp import stats
from spss_mcp.data import load


def test_full_reliability_output(settings):
    ds = load("survey_study.sav", settings)
    out = stats.reliability(ds, ["q1", "q2", "q3", "q4"], settings, "Cognitive", ["descriptive", "scale", "corr"])
    for part in ("Reliability Analysis: Cognitive", "Item Statistics", "Inter-Item Correlation Matrix",
                 "Squared Multiple Correlation", "Scale Statistics", "/SCALE('Cognitive') ALL",
                 "/STATISTICS=DESCRIPTIVE SCALE CORR"):
        assert part in out
    m = ds.df[["q1", "q2", "q3", "q4"]].dropna().to_numpy(float)
    smc = 1 - 1 / np.diag(np.linalg.inv(np.corrcoef(m, rowvar=False)))
    assert f"{smc[0]:.3f}" in out
    total = m.sum(axis=1)
    assert f"{total.mean():.4f}" in out and f"{total.var(ddof=1):.3f}" in out
    has_spss = "-0.156" in out and "-0.332" in out  # still matches SPSS
    assert has_spss


def test_syntax_follows_chosen_options(settings):
    ds = load("survey_study.sav", settings)
    out = stats.reliability(ds, ["q1", "q2"], settings, "Scale", [])
    assert "/STATISTICS" not in out and "Squared Multiple" not in out and "Item Statistics" not in out
    out = stats.reliability(ds, ["q1", "q2"], settings, "Scale", ["scale"])
    assert "/STATISTICS=SCALE\n" in out and "Scale Statistics" in out
