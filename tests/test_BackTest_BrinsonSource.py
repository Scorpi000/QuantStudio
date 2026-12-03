"""验证多层 Brinson 因子接入、区间选择和绑定校验。"""

import unittest

import pandas as pd

from QuantStudio.BackTest.PerformanceAnalysis.api import BrinsonLayerSource, BrinsonTreeSource, MultiLayerBrinsonModel
from QuantStudio.Core.CalcEngine import Engine
from QuantStudio.Core.Node import DTLocalContext
from QuantStudio.Factor.api import DataFactor, FactorContext


_DATES = list(pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"]))
_ENDS = _DATES[1:]


def _factor(data):
    return DataFactor(pd.DataFrame(data, index=_ENDS))


def _layer(portfolio, weights, benchmark, returns, benchmark_returns):
    return BrinsonLayerSource(
        deps={"p_weight": _factor(weights), "bmk_weight": _factor(benchmark),
              "p_return": returns, "bmk_return": benchmark_returns},
        args={"PortfolioID": portfolio, "SectionIDs": tuple(weights)},
    )


def _run(node, end_dates=None):
    context = FactorContext(DTRuler=_DATES, SectionIDs=["股票", "固收"])
    request = DTLocalContext(DTs=_ENDS if end_dates is None else end_dates)
    result, = Engine().run([node], context, fwd_data_list=[request])
    return result


class TestBrinsonSource(unittest.TestCase):
    """通过 Engine 执行原生截面接入。"""

    def test_native_sections_with_shared_security_factor(self):
        shared = _factor({"基金A": .020, "基金B": -.004, "基金C": .008}) * 1.0
        shared_bmk = _factor({"基金A": .010, "基金B": -.002, "基金C": .004})
        root = _layer("母组合", {"股票": .55, "固收": .45}, {"股票": .50, "固收": .50},
                      _factor({"固收": .002}), _factor({"固收": .001}))
        stock = _layer("股票组合", {"成长": .60, "价值": .40}, {"成长": .50, "价值": .50},
                       DataFactor(float("nan")), DataFactor(float("nan")))
        growth = _layer("成长组合", {"基金A": .75, "基金B": .25}, {"基金A": .60, "基金B": .40},
                        shared, shared_bmk)
        value = _layer("价值组合", {"基金A": .25, "基金C": .75}, {"基金A": .50, "基金C": .50},
                       shared, shared_bmk)
        source = BrinsonTreeSource(deps={"layers": (root, stock, growth, value)}, args={
            "PeriodDates": _DATES, "Children": {
                "母组合": {"股票": "股票组合"}, "股票组合": {"成长": "成长组合", "价值": "价值组合"},
            },
        })
        model = MultiLayerBrinsonModel(deps={"source": source}, args={"NodeLabels": source.NodeLabels})
        result = _run(model)
        leaves = [node for node in result["nodes"] if node["label"] == "基金A"]
        self.assertEqual({node["parent_id"] for node in leaves}, {"成长组合", "价值组合"})
        self.assertEqual(len({node["id"] for node in leaves}), 2)
        first = result["daily_returns"].query("node_id == '母组合'").iloc[0]
        self.assertAlmostEqual(first.portfolio, .00794)
        self.assertAlmostEqual(first.benchmark, .00355)
        effects = result["daily_effects"].loc[lambda rows: rows.child_id.isin({node["id"] for node in leaves})]
        self.assertTrue(effects.p_return.eq(.02).all())

    def test_inactive_branch_and_subperiod(self):
        root = _layer("母组合", {"股票": [.6, 0., .7], "固收": [.4, 1., .3]}, {"股票": .5, "固收": .5},
                      _factor({"股票": [None, .01, None], "固收": .002}), _factor({"股票": .01, "固收": .001}))
        stock = _layer("股票组合", {"基金A": [1., None, 1.]}, {"基金A": [1., None, 1.]},
                       _factor({"基金A": .020}), _factor({"基金A": .010}))
        source = BrinsonTreeSource(deps={"layers": (root, stock)}, args={
            "PeriodDates": _DATES, "Children": {"母组合": {"股票": "股票组合"}},
        })
        model = MultiLayerBrinsonModel(deps={"source": source})
        result = _run(model, _ENDS[1:2])
        returns = result["daily_returns"].iloc[0]
        self.assertEqual(returns.start_date, _DATES[1])
        self.assertEqual(returns.end_date, _DATES[2])
        self.assertAlmostEqual(returns.portfolio, .002)
        self.assertAlmostEqual(returns.benchmark, .0055)
        self.assertEqual(len(result["daily_returns"]), 1)

        held = root.new(deps={"p_weight": _factor({"股票": .6, "固收": .4}),
                              "bmk_weight": root.Dependencies.bmk_weight, "p_return": root.Dependencies.p_return,
                              "bmk_return": root.Dependencies.bmk_return})
        invalid = source.new(deps={"layers": (held, stock)})
        self.assertRaisesRegex(ValueError, "有实际权重但缺少当期层内明细", _run, invalid, _ENDS[1:2])

    def test_reject_invalid_bindings_and_dates(self):
        root = _layer("母组合", {"固收": 1.}, {"固收": 1.}, _factor({"固收": .002}), _factor({"固收": .001}))
        source = BrinsonTreeSource(deps={"layers": (root,)}, args={"PeriodDates": _DATES})
        self.assertRaisesRegex(ValueError, "原生截面 ID", root.new, args={"SectionIDs": ("固收", "固收")})
        self.assertRaisesRegex(ValueError, "严格递增", source.new, args={"PeriodDates": [_DATES[0], _DATES[0]]})
        unknown = source.new(args={"Children": {"母组合": {"固收": "未声明组合"}}})
        self.assertRaisesRegex(ValueError, "未声明的子组合", _run, unknown)
        unknown = source.new(args={"Children": {"母组合": {"股票": "母组合"}}})
        self.assertRaisesRegex(ValueError, "未声明的父组合或本地截面 ID", _run, unknown)
        self.assertRaisesRegex(ValueError, "未在 PeriodDates", _run, source, [_DATES[0]])
        self.assertRaisesRegex(ValueError, "必须连续", _run, source, [_ENDS[0], _ENDS[2]])


if __name__ == "__main__":
    unittest.main()
