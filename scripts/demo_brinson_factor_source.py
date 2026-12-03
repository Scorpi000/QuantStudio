"""演示用各父组合的原生 Factor 截面运行多层 Brinson 归因。

实现逻辑：
    母组合、股票组合和成长组合分别读取各自的权重与收益 Factor。
    通过父组合和本地 ID 绑定下层组合，再组装成归因模型接受的长表。
    示例中的期初权重已经按收益结束日对齐，内部组合收益由模型向上汇总。

使用方法：
    在 QuantStudio 仓库根目录运行 ``python scripts/demo_brinson_factor_source.py``。
    示例使用内存数据，打印母组合和各子组合的区间收益与归因效应。
"""

from datetime import datetime
from math import isclose

import pandas as pd

from QuantStudio.BackTest.PerformanceAnalysis.api import BrinsonLayerSource, BrinsonTreeSource, MultiLayerBrinsonModel
from QuantStudio.Core.CalcEngine import Engine
from QuantStudio.Core.Node import DTLocalContext
from QuantStudio.Factor.api import DataFactor, FactorContext


def _layer(portfolio_id, section_ids, end_dates, **data):
    """为示例构造一个父组合的四个内存因子。"""
    return BrinsonLayerSource(
        deps={name: DataFactor(pd.DataFrame(values, index=end_dates, columns=section_ids))
              for name, values in data.items()},
        args={"PortfolioID": portfolio_id, "SectionIDs": section_ids},
    )


def main():
    """组装四级组合树并验证首期数据和区间归因。"""
    dates = [datetime(2026, 1, day) for day in (5, 6, 7)]
    end_dates = dates[1:]
    root = _layer(
        "母组合", ("股票", "固收"), end_dates,
        p_weight=[[.60, .40], [.55, .45]], bmk_weight=[[.55, .45], [.50, .50]],
        p_return=[[None, .002], [None, .001]], bmk_return=[[None, .001], [None, .001]],
    )
    stock = _layer(
        "股票组合", ("成长", "价值"), end_dates,
        p_weight=[[.70, .30], [.65, .35]], bmk_weight=[[.60, .40], [.60, .40]],
        p_return=[[None, .012], [None, .004]], bmk_return=[[None, .009], [None, .002]],
    )
    growth = _layer(
        "成长组合", ("基金A", "基金B"), end_dates,
        p_weight=[[.80, .20], [.75, .25]], bmk_weight=[[.75, .25], [.75, .25]],
        p_return=[[.020, -.005], [-.010, .008]], bmk_return=[[.010, .001], [-.004, .005]],
    )

    source = BrinsonTreeSource(
        deps={"layers": (root, stock, growth)},
        args={"PeriodDates": dates, "Children": {
            "母组合": {"股票": "股票组合"},
            "股票组合": {"成长": "成长组合"},
        }},
    )
    model = MultiLayerBrinsonModel(deps={"source": source}, args={"NodeLabels": source.NodeLabels})
    context = FactorContext(DTRuler=dates, SectionIDs=list(root.Args.SectionIDs))
    request = DTLocalContext(DTs=end_dates)
    result, = Engine().run([model], context, fwd_data_list=[request])

    first = result["daily_returns"].query("node_id == '母组合'").iloc[0]
    assert isclose(first.portfolio, .00926, abs_tol=1e-12)
    assert isclose(first.benchmark, .0049875, abs_tol=1e-12)

    for layer in (root, stock, growth):
        print(f"{layer.Args.PortfolioID}的 Factor 截面　{list(layer.Args.SectionIDs)}")
    print(f"\n母组合首期　组合 {first.portfolio:.4%}，基准 {first.benchmark:.4%}")
    print("\n各父组合区间收益与归因")
    effects = result["summary"]["effects"][["allocation", "selection", "interaction"]]
    local_totals = effects.groupby(level="parent_id", sort=False).sum()
    summary = result["summary"]["returns"].join(local_totals).rename(columns={
        "portfolio": "组合收益", "benchmark": "基准收益", "excess": "超额收益",
        "allocation": "配置效应", "selection": "选择效应", "interaction": "交互效应",
    })
    print(summary.to_string(float_format="{:.4%}".format))


if __name__ == "__main__":
    main()
