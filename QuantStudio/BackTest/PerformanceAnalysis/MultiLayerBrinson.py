"""逐层 Brinson 归因及对母组合贡献的展开。"""

import numpy as np
import pandas as pd
from pydantic import Field

from QuantStudio.BackTest.BackTestModel import BTNode
from QuantStudio.Core.Input import DependencyModel
from QuantStudio.Core.Node import Node
from QuantStudio.Tools.PerformanceAnalysisFun import calcBrinsonSignlePeriodExt, calcCarinoAdjustFactor


_PERIOD = ["start_date", "end_date"]
_EDGE = ["parent_id", "child_id"]
_WEIGHTS = ["p_weight", "bmk_weight"]
_RETURNS = ["p_return", "bmk_return"]
_EFFECTS = ["allocation", "selection", "interaction"]
_ROOT_EFFECTS = ["root_allocation", "root_selection", "root_interaction", "root_benchmark_basis"]


def _prepare_edges(data):
    """规范日期、数值和树结构，返回按父节点分组的输入。"""
    columns = _PERIOD + _EDGE + _WEIGHTS + _RETURNS
    missing = sorted(set(columns).difference(data.columns))
    if missing or data.empty:
        raise ValueError(f"归因输入为空或缺少字段 {missing}")
    edges = data[columns].copy()
    for name in _PERIOD:
        edges[name] = pd.to_datetime(edges[name], errors="raise")
    for name in _EDGE:
        if any(not isinstance(value, str) or not value.strip() for value in edges[name]):
            raise ValueError(f"{name} 必须为非空字符串")
    for name in _WEIGHTS + _RETURNS:
        edges[name] = pd.to_numeric(edges[name], errors="raise").astype(float)
    if (edges[_PERIOD].isna().any().any() or (edges.start_date >= edges.end_date).any()
            or edges.duplicated(["end_date", *_EDGE]).any()):
        raise ValueError("归因区间无效或同一期间出现重复的父子节点")
    periods = edges[_PERIOD].drop_duplicates().sort_values("end_date")
    if not periods.start_date.iloc[1:].reset_index(drop=True).equals(
            periods.end_date.iloc[:-1].reset_index(drop=True)):
        raise ValueError("归因区间必须连续，同一结束日期仅允许一个区间")
    if not np.isfinite(edges[_WEIGHTS]).all().all() or np.isinf(edges[_RETURNS]).any().any():
        raise ValueError("权重必须有限，收益率不能是无穷值")

    tree = edges[_EDGE].drop_duplicates()
    roots = set(tree.parent_id).difference(tree.child_id)
    if len(roots) != 1 or tree.child_id.duplicated().any():
        raise ValueError("组合树必须有唯一根节点，每个子节点只允许一个父节点")
    root = next(iter(roots))
    children = tree.groupby("parent_id", sort=False).child_id.agg(list).to_dict()
    order, pending = [], [root]
    while pending:
        node = pending.pop()
        order.append(node)
        pending.extend(reversed(children.get(node, ())))
    if len(order) != len(tree) + 1:
        raise ValueError("组合树存在环或未连接的分支")
    groups = {node: group.copy() for node, group in edges.sort_values("end_date").groupby("parent_id")}
    if groups[root].end_date.nunique() != len(periods):
        raise ValueError("母组合必须覆盖全部归因区间")
    for node, group in groups.items():
        weights = group.groupby("end_date")[_WEIGHTS].sum()
        invalid = ~np.isclose(weights, 1, atol=1e-8, rtol=0).all(axis=1)
        if invalid.any():
            raise ValueError(f"{node} 在 {weights.index[invalid][0]} 的组合或基准权重之和不为 1")
    return tree, order, children, groups


def _calculate_local(order, children, groups):
    """自底向上计算各节点的三项效应和本层收益。"""
    returns = {}
    for node in reversed(order):
        if node not in groups:
            continue
        group = groups[node]
        for child in children[node]:
            if child not in returns:
                continue
            rows = group.loc[group.child_id.eq(child)]
            child_returns = returns[child]
            if not child_returns.index.isin(rows.end_date).all():
                raise ValueError(f"子组合 {child} 的归因区间缺少父层记录")
            actual = rows.end_date.map(child_returns.portfolio)
            benchmark = rows.end_date.map(child_returns.benchmark)
            covered = actual.notna()
            if (~covered & rows.p_weight.ne(0)).any():
                raise ValueError(f"子组合 {child} 有实际权重但缺少当期层内明细")
            provided = covered & rows.p_return.notna()
            if not np.allclose(rows.loc[provided, "p_return"], actual[provided], atol=1e-10, rtol=0):
                raise ValueError(f"子组合 {child} 的实际收益与父层记录不一致")
            group.loc[rows.index, "p_return"] = actual.combine_first(rows.p_return)
            group.loc[rows.index, "bmk_return"] = rows.bmk_return.combine_first(benchmark)
        incomplete = group[_RETURNS].isna().any(axis=1)
        if incomplete.any():
            row = group.loc[incomplete].iloc[0]
            raise ValueError(f"{node} → {row.child_id} 在 {row.end_date} 缺少实际或基准收益率")
        effects = calcBrinsonSignlePeriodExt(group)
        group[_EFFECTS] = effects[_EFFECTS]
        group["excess"] = group[_EFFECTS].sum(axis=1)
        totals = effects.assign(end_date=group.end_date).groupby("end_date")[["portfolio", "benchmark"]].sum()
        totals["start_date"] = group.groupby("end_date").start_date.first()
        totals["link_factor"] = calcCarinoAdjustFactor(totals)
        returns[node] = totals
        np.testing.assert_allclose(group.groupby("end_date").excess.sum(),
                                   totals.portfolio - totals.benchmark, atol=1e-10, rtol=0)
    return returns


def _expand_contributions(order, children, groups, returns):
    """以实际权重向下展开选择与交互，保留基准口径差异。"""
    root = order[0]
    exposures = {root: pd.Series(1.0, index=returns[root].index)}
    for node in order:
        if node not in groups:
            continue
        group = groups[node]
        exposure = group.end_date.map(exposures.pop(node))
        group["root_branch"] = exposure * group.excess
        group[_ROOT_EFFECTS[:3]] = group[_EFFECTS].mul(exposure, axis=0)
        group["root_benchmark_basis"] = 0.0
        for child in children[node]:
            if child not in returns:
                continue
            rows = group.loc[group.child_id.eq(child)]
            child_benchmark = rows.end_date.map(returns[child].benchmark).dropna()
            pos = child_benchmark.index
            weight = rows.loc[pos, "p_weight"] * exposure.loc[pos]
            exposures[child] = pd.Series(weight.to_numpy(), index=rows.loc[pos, "end_date"])
            group.loc[pos, ["root_selection", "root_interaction"]] = 0.0
            group.loc[pos, "root_benchmark_basis"] = weight * (child_benchmark - rows.loc[pos, "bmk_return"])
    effects = pd.concat([groups[node] for node in order if node in groups], ignore_index=True)
    root_daily = effects.groupby("end_date")[_ROOT_EFFECTS].sum().sum(axis=1)
    np.testing.assert_allclose(root_daily, returns[root].portfolio - returns[root].benchmark,
                               atol=1e-10, rtol=0)
    return effects


def summarizeMultiLayerBrinson(result, start_date=None, end_date=None):
    """对选定区间重新链接各层归因和母组合贡献。

    Args:
        result: ``MultiLayerBrinsonModel`` 的计算结果。
        start_date: 收益结束日期的下界，包含该日。
        end_date: 收益结束日期的上界，包含该日。

    Returns:
        dict: ``returns`` 为各节点的复利收益，``effects`` 为各父子边的汇总。
    """
    returns = result["daily_returns"]
    dates = returns.end_date
    mask = dates.notna()
    if start_date is not None:
        mask &= dates.ge(pd.Timestamp(start_date))
    if end_date is not None:
        mask &= dates.le(pd.Timestamp(end_date))
    returns = returns.loc[mask].copy()
    if returns.empty:
        raise ValueError("选定区间内没有归因数据")
    root = result["root_id"]
    for _, group in returns.groupby("node_id", sort=False):
        returns.loc[group.index, "link_factor"] = calcCarinoAdjustFactor(group)
    root_returns = returns.loc[returns.node_id.eq(root)].set_index("end_date")
    effects = result["daily_effects"].loc[lambda frame: frame.end_date.isin(root_returns.index)].copy()
    local_key = pd.MultiIndex.from_frame(effects[["parent_id", "end_date"]])
    link = returns.set_index(["node_id", "end_date"]).link_factor
    effects[_EFFECTS] = effects[_EFFECTS].mul(link.reindex(local_key).to_numpy(), axis=0)
    root_fields = [*_ROOT_EFFECTS, "root_branch"]
    effects[root_fields] = effects[root_fields].mul(effects.end_date.map(root_returns.link_factor), axis=0)
    linked = effects.groupby(_EDGE, sort=False)[_EFFECTS + root_fields].sum()
    linked["excess"] = linked[_EFFECTS].sum(axis=1)
    node_returns = (1 + returns.set_index("node_id")[["portfolio", "benchmark"]]).groupby(level=0, sort=False).prod() - 1
    node_returns["excess"] = node_returns.portfolio - node_returns.benchmark
    local_total = linked.excess.groupby(level="parent_id").sum()
    np.testing.assert_allclose(local_total, node_returns.excess.reindex(local_total.index), atol=1e-10, rtol=0)
    np.testing.assert_allclose(linked[_ROOT_EFFECTS].sum().sum(), node_returns.loc[root, "excess"], atol=1e-10, rtol=0)
    return {"returns": node_returns, "effects": linked}


class MultiLayerBrinsonModel(BTNode):
    """对组合树的每个内部节点进行 Brinson 归因。

    依赖节点返回长表，日期列为 ``start_date``、``end_date``，节点列为
    ``parent_id``、``child_id``，数值列为 ``p_weight``、``bmk_weight``、
    ``p_return``、``bmk_return``。同一父节点两侧期初权重各加总为 1，
    实际和基准区间收益使用小数，现金可显式作为子节点。子组合收益可用空值
    请求由内部数据推导；显式填入的父层基准允许与子层基准不同。
    """

    __QS_ParallelBroadcast__ = True

    class __QS_DepClass__(DependencyModel):
        source: Node = Field(title="组合树分期权重与收益")

    class __QS_ArgClass__(BTNode.__QS_ArgClass__):
        Name: str = Field(default="多层 Brinson 归因", frozen=True, title="名称")
        NodeLabels: dict[str, str] = Field(default_factory=dict, frozen=True, title="节点显示名称")

    def backward_compute(self, path, inputs, context, local_context=None):
        """计算各层归因、母组合贡献及默认的全区间汇总。"""
        data = inputs.source
        if not isinstance(data, pd.DataFrame):
            raise TypeError("归因输入节点必须返回 pandas DataFrame")
        if local_context is not None and "end_date" in data:
            data = data.loc[pd.to_datetime(data.end_date).isin(local_context.DTs)]
        tree, order, children, groups = _prepare_edges(data.reset_index(drop=True))
        returns = _calculate_local(order, children, groups)
        effects = _expand_contributions(order, children, groups, returns)
        parents = tree.set_index("child_id").parent_id.to_dict()
        result = {
            "root_id": order[0],
            "nodes": [{"id": node, "parent_id": parents.get(node), "label": self.Args.NodeLabels.get(node, node)}
                      for node in order],
            "daily_returns": pd.concat([returns[node].assign(node_id=node).reset_index()
                                        for node in order if node in returns], ignore_index=True),
            "daily_effects": effects,
        }
        result["summary"] = summarizeMultiLayerBrinson(result)
        return result
