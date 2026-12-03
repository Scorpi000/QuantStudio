"""验证多层 Brinson 的局部效应、母组合贡献及日期范围。"""

import unittest

import numpy as np
import pandas as pd
from pydantic import Field

from QuantStudio.BackTest.BackTestModel import BTNode
from QuantStudio.BackTest.PerformanceAnalysis.api import MultiLayerBrinsonModel, summarizeMultiLayerBrinson
from QuantStudio.Core.CalcEngine import Engine
from QuantStudio.Core.Input import EmptyDependencies
from QuantStudio.Core.Node import Context, DTLocalContext
from QuantStudio.Tools.PerformanceAnalysisFun import calcBrinsonSignlePeriodExt


class Edges(BTNode):
    """返回固定长表供计算图测试。"""

    __QS_DepClass__ = EmptyDependencies

    class __QS_ArgClass__(BTNode.__QS_ArgClass__):
        Data: pd.DataFrame = Field(repr=False)

    def backward_compute(self, path, inputs, context, local_context=None):
        return self.Args.Data


def _data():
    dates = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"])
    pairs = [
        [("root", "A", .6, .5, np.nan, .04), ("root", "B", .4, .5, .02, .02),
         ("A", "X", .5, .5, .04, .02), ("A", "Y", .5, .5, .02, .02)],
        [("root", "A", .2, .5, np.nan, np.nan), ("root", "B", .8, .5, .01, .02),
         ("A", "X", .75, .5, .03, .01), ("A", "Y", .25, .5, .01, .03)],
        [("root", "A", 0., .5, .02, .02), ("root", "B", 1., .5, .02, .01)],
    ]
    columns = ["start_date", "end_date", "parent_id", "child_id", "p_weight", "bmk_weight", "p_return", "bmk_return"]
    return pd.DataFrame([(start, end, *edge) for start, end, group in zip(dates, dates[1:], pairs)
                         for edge in group], columns=columns)


def _run(data, dates=None):
    dates = data.end_date.drop_duplicates().sort_values().to_list() if dates is None else dates
    model = MultiLayerBrinsonModel(deps={"source": Edges(args={"Data": data})}, args={"NodeLabels": {"A": "组合甲"}})
    return Engine().run([model], Context(), fwd_data_list=[DTLocalContext(DTs=dates)])[0]


class TestMultiLayerBrinson(unittest.TestCase):
    """局部计算与向母组合的展开分别可核对。"""

    def test_single_level_matches_existing_formula(self):
        data = _data().query("parent_id == 'root'").assign(p_return=lambda x: x.p_return.fillna(.03),
                                                           bmk_return=lambda x: x.bmk_return.fillna(.02))
        result = _run(data)
        names = ["allocation", "selection", "interaction"]
        np.testing.assert_allclose(result["daily_effects"][names], calcBrinsonSignlePeriodExt(data)[names])

    def test_expansion_benchmark_basis_and_inactive_branch(self):
        result = _run(_data())
        self.assertEqual([item["id"] for item in result["nodes"]], ["root", "A", "X", "Y", "B"])
        self.assertEqual(result["nodes"][1]["label"], "组合甲")
        first = summarizeMultiLayerBrinson(result, "2026-01-05", "2026-01-05")
        edge = first["effects"].loc[("root", "A")]
        self.assertAlmostEqual(edge.allocation, .004)
        self.assertAlmostEqual(edge.selection, -.005)
        self.assertAlmostEqual(edge.interaction, -.001)
        self.assertAlmostEqual(edge.root_benchmark_basis, -.012)
        self.assertAlmostEqual(edge.root_selection, 0.)
        self.assertAlmostEqual(edge.root_interaction, 0.)
        self.assertAlmostEqual(first["effects"].loc["A"].root_selection.sum(), .006)
        self.assertAlmostEqual(first["returns"].loc["root", "excess"], -.004)
        self.assertEqual(result["daily_returns"].query("node_id == 'A'").shape[0], 2)

    def test_interval_relink_matches_engine_request(self):
        data = _data()
        whole = _run(data)
        subperiod = _run(data, list(pd.to_datetime(["2026-01-06", "2026-01-07"])))
        linked = summarizeMultiLayerBrinson(whole, "2026-01-06", "2026-01-07")
        for name, table in linked.items():
            pd.testing.assert_frame_equal(table, subperiod["summary"][name])

    def test_reject_ambiguous_or_incomplete_input(self):
        data = _data()
        self.assertRaisesRegex(ValueError, "重复", _run, pd.concat([data, data.iloc[:1]]))
        self.assertRaisesRegex(ValueError, "缺少当期层内", _run, data.drop(index=[2, 3]))
        data.loc[0, "p_return"] = .04
        self.assertRaisesRegex(ValueError, "实际收益与父层记录不一致", _run, data)


if __name__ == "__main__":
    unittest.main()
