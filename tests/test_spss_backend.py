"""The SPSS backend end to end, with a stand-in for SPSS's `spss` module.

Real IBM SPSS isn't available in CI, so a fake `spss` module records the
syntax it is given and writes OMS output files the way SPSS would. This
checks everything on our side: syntax building, quoting, the worker process,
output capture and saved files.
"""

import shutil
import sys
from dataclasses import replace
from pathlib import Path

import anyio
import pytest
from mcp import Client

from spss_mcp import spss_syntax as sx
from spss_mcp.safety import SafetyError
from spss_mcp.server import build_server
from spss_mcp.spss_backend import tabtext_to_markdown

FAKE_SPSS = r'''
import os, re
class SpssError(Exception):
    pass
def StartSPSS():
    pass
def StopSPSS():
    pass
def GetLastErrorLevel():
    return 0
def Submit(syntax):
    with open(os.environ["FAKE_SPSS_LOG"], "a", encoding="utf-8") as f:
        f.write(syntax + "\n=====\n")
    print("SPSS noise on stdout")
    if "fail_me" in syntax:
        raise SpssError("Error # 701. An undefined variable name was found.")
    for kind, raw in re.findall(r"FORMAT=(TABTEXT|SPV|PDF) OUTFILE='((?:[^']|'')*)'", syntax):
        path = raw.replace("''", "'")
        if kind == "TABTEXT":
            with open(path, "w", encoding="utf-8-sig") as f:
                f.write("Notes\nOutput Created\tsecret-notes\n\nReliability Statistics\n"
                        "Cronbach's Alpha\tN of Items\n.812\t4\n\nItem | with `pipe`\n")
        else:
            with open(path, "wb") as f:
                f.write(b"fake " + kind.encode())
'''


@pytest.fixture
def spss_settings(settings, tmp_path, monkeypatch):
    fake = tmp_path / "fake_spss"
    fake.mkdir()
    (fake / "spss.py").write_text(FAKE_SPSS)
    log = tmp_path / "submitted.sps"
    monkeypatch.setenv("PYTHONPATH", str(fake))
    monkeypatch.setenv("FAKE_SPSS_LOG", str(log))
    s = replace(settings, backend="spss", spss_python=Path(sys.executable))
    return s, log


def _call(s, tool, args):
    async def run():
        async with Client(build_server(s)) as client:
            return await client.call_tool(tool, args)
    r = anyio.run(run)
    return r, "".join(c.text for c in r.content)


def test_reliability_runs_in_spss_with_filter(spss_settings):
    s, log = spss_settings
    r, text = _call(s, "reliability_analysis", {
        "file": "survey_study.sav", "items": ["q1", "q2", "q3", "q4"], "scale_name": "Cognitive",
        "case_filter": {"all": [{"var": "gender", "op": "eq", "value": 1}]},
        "exclude_straightliners": ["q1", "q2", "q3", "q4"]})
    assert not r.is_error, text
    assert "Results from IBM SPSS Statistics" in text and "0.812" not in text and ".812" in text
    assert "secret-notes" not in text                  # Notes table dropped
    assert "`pipe`" not in text                        # SPSS text is cleaned too
    sent = log.read_text(encoding="utf-8")
    assert "GET FILE='" in sent and "survey_study.sav'." in sent
    assert "COMPUTE mcp_sd = SD(q1, q2, q3, q4)." in sent
    assert "COMPUTE mcp_filter = (gender = 1) AND (MISSING(mcp_sd) OR mcp_sd > 0)." in sent
    assert "FILTER BY mcp_filter." in sent
    assert "RELIABILITY /VARIABLES=q1 q2 q3 q4\n  /SCALE('Cognitive') ALL" in sent
    assert "/STATISTICS=DESCRIPTIVE SCALE CORR" in sent
    assert "SAVE" not in sent.upper().replace("OMS", "")
    saved = sorted(p.suffix for p in s.output_dir.iterdir())
    assert saved == [".pdf", ".spv"]


def test_each_tool_builds_syntax(spss_settings):
    s, log = spss_settings
    calls = [
        ("frequencies", {"file": "survey_study.sav", "variables": ["gender"]}, "FREQUENCIES VARIABLES=gender"),
        ("descriptives", {"file": "survey_study.sav", "variables": ["q1"]}, "DESCRIPTIVES VARIABLES=q1"),
        ("crosstabs", {"file": "survey_study.sav", "row": "gender", "column": "major"}, "CROSSTABS /TABLES=gender BY major"),
        ("t_test", {"file": "experiment_study.sav", "test_type": "independent", "variables": ["posttest"], "grouping_variable": "group"}, "T-TEST GROUPS=group(1 2)"),
        ("t_test", {"file": "experiment_study.sav", "test_type": "paired", "pairs": [["pretest", "posttest"]]}, "T-TEST PAIRS=pretest WITH posttest (PAIRED)"),
        ("t_test", {"file": "experiment_study.sav", "test_type": "one_sample", "variables": ["posttest"], "test_value": 70}, "T-TEST /TESTVAL=70"),
        ("one_way_anova", {"file": "survey_study.sav", "dependent": "engagement_total", "factor": "major"}, "ONEWAY engagement_total BY major"),
        ("general_linear_model", {"file": "survey_study.sav", "dependent": "engagement_total", "factors": ["gender", "major"]}, "/DESIGN=gender major gender*major."),
        ("correlations", {"file": "survey_study.sav", "variables": ["q1", "q2"], "method": "spearman"}, "NONPAR CORR /VARIABLES=q1 q2"),
        ("linear_regression", {"file": "survey_study.sav", "dependent": "engagement_total", "predictors": ["q1", "q2"]}, "/METHOD=ENTER q1 q2"),
        ("logistic_regression", {"file": "survival_study.sav", "dependent": "status", "predictors": ["treatment", "time"]}, "LOGISTIC REGRESSION VARIABLES status"),
        ("nonparametric_test", {"file": "experiment_study.sav", "test": "mann_whitney", "variable": "posttest", "grouping_variable": "group"}, "NPAR TESTS /M-W=posttest BY group(1 2)"),
        ("nonparametric_test", {"file": "survey_study.sav", "test": "kruskal_wallis", "variable": "engagement_total", "grouping_variable": "major"}, "/K-W=engagement_total BY major(1 3)"),
        ("nonparametric_test", {"file": "experiment_study.sav", "test": "wilcoxon", "pairs": [["pretest", "posttest"]]}, "/WILCOXON=pretest WITH posttest (PAIRED)"),
        ("nonparametric_test", {"file": "survey_study.sav", "test": "friedman", "variables": ["q1", "q2", "q3"]}, "/FRIEDMAN=q1 q2 q3"),
        ("normality_test", {"file": "survey_study.sav", "variables": ["engagement_total"]}, "EXAMINE VARIABLES=engagement_total"),
        ("factor_analysis", {"file": "survey_study.sav", "variables": ["q1", "q2", "q3", "q4"], "n_factors": 2}, "/CRITERIA FACTORS(2) ITERATE(25)\n  /EXTRACTION PC"),
    ]
    for tool, args, expected in calls:
        r, text = _call(s, tool, args)
        assert not r.is_error, (tool, text)
        assert expected in log.read_text(encoding="utf-8"), (tool, expected)


def test_spss_error_is_reported(spss_settings, monkeypatch):
    s, log = spss_settings
    import pandas as pd, pyreadstat
    pyreadstat.write_sav(pd.DataFrame({"fail_me": [1.0, 2, 3], "y": [1.0, 2, 4]}), str(s.data_dirs[0] / "f.sav"))
    r, text = _call(s, "descriptives", {"file": "f.sav", "variables": ["fail_me"]})
    assert r.is_error and "Error # 701" in text and "SPSS noise on stdout" in text


def test_missing_spss_module_is_explained(spss_settings, monkeypatch):
    s, _ = spss_settings
    monkeypatch.delenv("PYTHONPATH")
    r, text = _call(s, "check_spss", {})
    assert r.is_error and "Could not import SPSS's 'spss' module (ModuleNotFoundError" in text
    assert "Python used:" in text


def test_check_spss(spss_settings):
    s, _ = spss_settings
    r, text = _call(s, "check_spss", {})
    assert not r.is_error and "SPSS connection works" in text


def test_csv_is_refused_by_spss_backend(spss_settings):
    s, _ = spss_settings
    (s.data_dirs[0] / "d.csv").write_text("a,b\n1,2\n3,4\n5,7\n")
    r, text = _call(s, "descriptives", {"file": "d.csv", "variables": ["a"]})
    assert r.is_error and "Save a CSV as .sav" in text


@pytest.mark.parametrize("bad", ["a b", "x'", "q1)/X", "ALL", "1abc", "a.", "x\nHOST", ""])
def test_unsafe_names_never_reach_syntax(bad):
    with pytest.raises(SafetyError):
        sx.name(bad)


def test_quoting():
    assert sx.string("it's") == "'it''s'"
    assert sx.path(Path("/tmp/o'brien/data.sav")) == "'/tmp/o''brien/data.sav'"
    assert sx.path(Path("C:\\Users\\x\\d.sav")) == "'C:/Users/x/d.sav'"
    for bad in ["a\nb", "a\rb", "x\x00"]:
        with pytest.raises(SafetyError):
            sx.string(bad)
    assert sx.number(2.0) == "2" and sx.number(0.5) == "0.5"
    with pytest.raises(SafetyError):
        sx.number(float("inf"))


def test_tabtext_parsing():
    md = tabtext_to_markdown("Notes\nA\tB\n\nTitle\nx\ty\n1\t2\t3\n", 10_000)
    assert "Notes" not in md and "**Title**" in md and "| x | y |   |" in md and "| 1 | 2 | 3 |" in md


@pytest.mark.skipif(not shutil.which("python3.11"), reason="python3.11 not installed")
def test_worker_runs_on_older_python(spss_settings):
    """SPSS bundles older Pythons; the worker must run on them."""
    s, log = spss_settings
    s = replace(s, spss_python=Path(shutil.which("python3.11")).resolve())
    r, text = _call(s, "descriptives", {"file": "survey_study.sav", "variables": ["q1"]})
    assert not r.is_error, text
    assert "DESCRIPTIVES VARIABLES=q1" in log.read_text(encoding="utf-8")


def test_stray_stdout_does_not_hide_the_result(spss_settings):
    s, _ = spss_settings
    r, text = _call(s, "check_spss", {})   # the fake prints to stdout without a newline problem
    assert not r.is_error


def test_renamed_columns_are_refused(spss_settings):
    s, _ = spss_settings
    import pandas as pd, pyreadstat
    # A CSV header with odd characters gets cleaned; SPSS couldn't find the cleaned name.
    pyreadstat.write_sav(pd.DataFrame({"ok": [1.0, 2, 3, 4]}), str(s.data_dirs[0] / "r.sav"))
    from spss_mcp.data import load
    ds = load("r.sav", s)
    from dataclasses import replace as dc_replace
    ds2 = dc_replace(ds, renamed=frozenset({"ok"}))
    from spss_mcp import spss_backend
    with pytest.raises(SafetyError, match="cleaned-up version"):
        spss_backend.run(ds2, "descriptives", [], sx.descriptives(["ok"]), "", s)
