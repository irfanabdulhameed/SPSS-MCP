"""End-to-end through the MCP protocol, using the SDK's in-process client."""

import anyio
from mcp import Client

from spss_mcp.server import build_server

EXPECTED_TOOLS = {
    "server_info", "list_data_files", "describe_dataset", "preview_rows", "frequencies", "descriptives",
    "crosstabs", "t_test", "one_way_anova", "general_linear_model", "correlations", "linear_regression",
    "logistic_regression", "nonparametric_test", "normality_test", "reliability_analysis", "factor_analysis",
    "compute_scale_score", "reverse_code", "recode_values", "check_spss",
}


def _text(result) -> str:
    return "".join(getattr(c, "text", "") for c in result.content)


def test_protocol_round_trip(settings):
    async def run():
        async with Client(build_server(settings)) as client:
            tools = (await client.list_tools()).tools
            assert {t.name for t in tools} == EXPECTED_TOOLS
            writers = {t.name for t in tools if not t.annotations.read_only_hint}
            assert writers == {"compute_scale_score", "reverse_code", "recode_values"}

            files = await client.call_tool("list_data_files", {})
            assert "survey_study.sav" in _text(files)

            desc = await client.call_tool("describe_dataset", {"file": "survey_study.sav"})
            assert "200 cases" in _text(desc)

            t = await client.call_tool("t_test", {"file": "experiment_study.sav", "test_type": "paired",
                                                  "pairs": [["pretest", "posttest"]]})
            assert not t.is_error and "-12.836" in _text(t)

            bad = await client.call_tool("describe_dataset", {"file": "../../../etc/passwd"})
            assert bad.is_error and "not found inside the allowed data folders" in _text(bad)
            assert "passwd" not in _text(bad)

            nope = await client.call_tool("preview_rows", {"file": "survey_study.sav", "rows": 10_000})
            assert nope.is_error

    anyio.run(run)
