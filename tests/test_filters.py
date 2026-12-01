"""Case selection: same cases in Python as FILTER BY would keep in SPSS."""

import anyio
import numpy as np
import pandas as pd
import pytest
from mcp import Client

from spss_mcp import filters, stats
from spss_mcp.data import load
from spss_mcp.safety import SafetyError
from spss_mcp.server import build_server


def _survey(settings):
    rows = {
        "consent": [1, 1, 1, 2, 1, 1, np.nan, 1],
        "role": ["a", "b", "a", "a", "c", "b", "a", "a"],
        "age": [20, 17, 30, 40, 25, 50, 33, 22],
        "q1": [3, 1, 4, 5, 2, 5, 3, 3], "q2": [3, 2, 5, 4, 2, 4, 2, 3], "q3": [3, 1, 4, 5, 3, 5, 3, 3],
    }
    import pyreadstat
    path = settings.data_dirs[0] / "screen.sav"
    pyreadstat.write_sav(pd.DataFrame(rows), str(path), variable_value_labels={"consent": {1: "Yes", 2: "No"}})
    return load("screen.sav", settings)


def test_conditions_and_counts(settings):
    ds = _survey(settings)
    spec = {"all": [{"var": "consent", "op": "eq", "value": "Yes"}, {"var": "age", "op": "ge", "value": 18}]}
    out, summary, syntax = filters.apply(ds, spec, None, settings)
    assert len(out.df) == 5            # drops: age 17, consent No, consent missing
    assert "| Cases in file | 8 |" in summary and "| After filter | 5 |" in summary
    assert "matched value label code 1" in summary
    assert syntax == ["COMPUTE mcp_filter = (consent = 1 AND age >= 18).", "FILTER BY mcp_filter.", "EXECUTE."]
    assert len(ds.df) == 8             # the cached dataset is not changed


def test_any_in_not_in_missing(settings):
    ds = _survey(settings)
    spec = {"any": [{"var": "role", "op": "in", "values": ["b", "c"]}, {"var": "consent", "op": "missing"}]}
    out, _, syntax = filters.apply(ds, spec, None, settings)
    assert len(out.df) == 4
    assert "ANY(role, 'b', 'c') OR MISSING(consent)" in syntax[0]
    out2, _, syntax2 = filters.apply(ds, {"all": [{"var": "role", "op": "not_in", "values": ["a"]}]}, None, settings)
    assert len(out2.df) == 3 and "NOT ANY(role, 'a')" in syntax2[0]


def test_straightliners(settings):
    ds = _survey(settings)
    out, summary, syntax = filters.apply(ds, None, ["q1", "q2", "q3"], settings)
    assert len(out.df) == 6            # cases 1 and 8 answered 3,3,3
    assert "2 removed" in summary
    assert syntax[0] == "COMPUTE mcp_sd = SD(q1, q2, q3)."
    assert "(MISSING(mcp_sd) OR mcp_sd > 0)" in syntax[1]


def test_filter_changes_the_analysis_n(settings):
    ds = _survey(settings)
    out, _, _ = filters.apply(ds, {"all": [{"var": "consent", "op": "eq", "value": 1}]}, ["q1", "q2", "q3"], settings)
    assert "Cases: 4 valid" in stats.reliability(out, ["q1", "q2", "q3"], settings)


@pytest.mark.parametrize("spec", [
    {"all": [{"var": "age", "op": "between", "value": 1}]},
    {"all": [{"var": "nope", "op": "eq", "value": 1}]},
    {"all": [{"var": "age", "op": "eq"}]},
    {"all": [{"var": "age", "op": "eq", "value": "__import__('os')"}]},
    {"all": [{"var": "role", "op": "gt", "value": "a"}]},
    {"all": []},
    {"all": [{"var": "age", "op": "eq", "value": 1}], "any": []},
    {"all": [{"all": [{"all": [{"all": [{"all": [{"var": "age", "op": "eq", "value": 1}]}]}]}]}]},
    {"all": [{"var": "age", "op": "eq", "value": float("nan")}]},
    {"all": [{"var": "age", "op": "eq", "value": 1, "code": "x"}]},
    {"all": [{"var": "age", "op": "gt", "value": 1000}]},
])
def test_bad_filters_are_refused(settings, spec):
    with pytest.raises(SafetyError):
        filters.apply(_survey(settings), spec, None, settings)


def test_text_values_are_quoted_and_line_breaks_refused(settings):
    ds = _survey(settings)
    ds.df.loc[0, "role"] = "it's"
    _, _, syntax = filters.apply(ds, {"all": [{"var": "role", "op": "eq", "value": "it's"}]}, None, settings)
    assert "role = 'it''s'" in syntax[0]
    with pytest.raises(SafetyError):
        filters.apply(ds, {"all": [{"var": "role", "op": "eq", "value": "a'.\nHOST COMMAND=['x']."}]}, None, settings)


def test_filter_through_mcp(settings):
    _survey(settings)

    async def run():
        async with Client(build_server(settings)) as client:
            r = await client.call_tool("reliability_analysis", {
                "file": "screen.sav", "items": ["q1", "q2", "q3"], "scale_name": "Engagement",
                "case_filter": {"all": [{"var": "consent", "op": "eq", "value": "Yes"}]},
                "exclude_straightliners": ["q1", "q2", "q3"]})
            text = "".join(c.text for c in r.content)
            assert not r.is_error, text
            assert "Cases: 4 valid" in text and "FILTER BY mcp_filter" in text
            assert "/SCALE('Engagement') ALL" in text and "/STATISTICS=DESCRIPTIVE SCALE CORR" in text
            bad = await client.call_tool("reliability_analysis", {"file": "screen.sav", "items": ["q1", "q2"], "scale_name": "x'); HOST"})
            assert bad.is_error

    anyio.run(run)


def test_every_tool_accepts_a_filter(settings):
    """Filtered data has gaps in its row index; every procedure must cope."""
    flt = {"all": [{"var": "gender", "op": "eq", "value": 2}]}
    calls = [
        ("frequencies", {"variables": ["major"]}), ("descriptives", {"variables": ["q1"]}),
        ("crosstabs", {"row": "major", "column": "q1"}),
        ("t_test", {"test_type": "one_sample", "variables": ["q1"], "test_value": 3}),
        ("t_test", {"test_type": "paired", "pairs": [["q1", "q2"]]}),
        ("one_way_anova", {"dependent": "engagement_total", "factor": "major"}),
        ("general_linear_model", {"dependent": "engagement_total", "factors": ["major"]}),
        ("correlations", {"variables": ["q1", "q2", "q3"], "method": "kendall"}),
        ("linear_regression", {"dependent": "engagement_total", "predictors": ["q1", "q2"]}),
        ("nonparametric_test", {"test": "kruskal_wallis", "variable": "q1", "grouping_variable": "major"}),
        ("nonparametric_test", {"test": "mann_whitney", "variable": "q1", "grouping_variable": "major", "group1": 1, "group2": 2}),
        ("nonparametric_test", {"test": "wilcoxon", "pairs": [["q1", "q2"]]}),
        ("nonparametric_test", {"test": "friedman", "variables": ["q1", "q2", "q3"]}),
        ("normality_test", {"variables": ["engagement_total"]}),
        ("reliability_analysis", {"items": ["q1", "q2", "q3", "q4"]}),
        ("factor_analysis", {"variables": [f"q{i}" for i in range(1, 9)]}),
    ]

    async def run():
        async with Client(build_server(settings)) as client:
            for tool, args in calls:
                r = await client.call_tool(tool, {"file": "survey_study.sav", "case_filter": flt, **args})
                text = "".join(c.text for c in r.content)
                assert not r.is_error, (tool, text)
                assert "| After filter | 87 |" in text, tool

    anyio.run(run)
