"""将不同父组合的原生因子截面接入多层 Brinson 归因。"""

import json
from datetime import datetime

import pandas as pd
from pydantic import Field, field_validator

from QuantStudio.BackTest.BackTestModel import BTNode
from QuantStudio.Core.Input import DependencyModel
from QuantStudio.Factor.Factor import Factor, FactorContext, FactorInitData, FactorLocalContext


_WEIGHT_FIELDS = ["p_weight", "bmk_weight"]
_EDGE_COLUMNS = ["start_date", "end_date", "parent_id", "child_id", *_WEIGHT_FIELDS,
                 "p_return", "bmk_return"]


class BrinsonLayerSource(BTNode):
    """从一个父组合的原生截面读取 Brinson 输入。

    四个因子按收益区间结束时点标记。``p_weight`` 和 ``bmk_weight``
    表示直接父组合内的期初权重，``p_return`` 和 ``bmk_return`` 表示
    区间收益。两侧权重均缺失的记录视为当期无该子项，零仓位用数值零表示。
    内部组合的收益可以缺失，由归因模型根据下层数据汇总。
    """

    __QS_ParallelBroadcast__ = True

    class __QS_DepClass__(DependencyModel):
        p_weight: Factor = Field(title="实际期初权重")
        bmk_weight: Factor = Field(title="基准期初权重")
        p_return: Factor = Field(title="实际区间收益")
        bmk_return: Factor = Field(title="基准区间收益")

    class __QS_ArgClass__(BTNode.__QS_ArgClass__):
        Name: str = Field(default="Brinson 层内因子输入", frozen=True, title="名称")
        PortfolioID: str = Field(frozen=True, title="父组合 ID")
        SectionIDs: tuple[str, ...] = Field(min_length=1, frozen=True, title="原生截面 ID")

        @field_validator("PortfolioID")
        @classmethod
        def _validate_portfolio_id(cls, value):
            if not value.strip():
                raise ValueError("父组合 ID 不能为空")
            return value

        @field_validator("SectionIDs")
        @classmethod
        def _validate_section_ids(cls, ids):
            if any(not item.strip() for item in ids) or len(set(ids)) != len(ids):
                raise ValueError("原生截面 ID 不能为空或重复")
            return ids

    def init_compute(self, path, init_data, context):
        """使用本层截面初始化四个因子。"""
        if not isinstance(context, FactorContext):
            raise TypeError("BrinsonLayerSource 需要 FactorContext")
        requests = super().init_compute(path, init_data, context)
        ids = list(self.Args.SectionIDs)
        return [FactorInitData(DTRange=request.DTRange, SectionIDs=ids) for request in requests]

    def forward_compute(self, path, fwd_data, context):
        """向各因子传递本层的原生 ID 和收益结束时点。"""
        ids = list(self.Args.SectionIDs)
        request = FactorLocalContext(DTs=fwd_data.DTs, IDs=ids, SectionIDs=ids, PIDs=context.PIDList)
        return [request] * len(self.Deps), fwd_data

    def backward_compute(self, path, inputs, context, local_context=None):
        """返回以 ``end_date``、``local_id`` 标识的本层因子长表。"""
        dates, ids = local_context.DTs, self.Args.SectionIDs
        index = pd.MultiIndex.from_product([dates, ids], names=["end_date", "local_id"])
        values = {
            field: inputs[field].reindex(index=dates, columns=ids).to_numpy().ravel()
            for field in type(self.Dependencies).model_fields
        }
        frame = pd.DataFrame(values, index=index).reset_index()
        return frame.dropna(subset=_WEIGHT_FIELDS, how="all")


class BrinsonTreeSource(BTNode):
    """将各层因子长表组装成 ``MultiLayerBrinsonModel`` 需要的输入。

    ``Children`` 按父组合 ID 配置，将该组合的本地截面 ID 映射到下层的
    ``PortfolioID``。未绑定下层的本地 ID 表示叶子。``PeriodDates``
    包含首个区间起点及全部收益区间结束时点，运行时请求连续的结束时点。
    """

    __QS_ParallelBroadcast__ = True

    class __QS_DepClass__(DependencyModel):
        layers: tuple[BrinsonLayerSource, ...] = Field(min_length=1, title="各父组合的因子输入")

    class __QS_ArgClass__(BTNode.__QS_ArgClass__):
        Name: str = Field(default="Brinson 组合树输入", frozen=True, title="名称")
        Children: dict[str, dict[str, str]] = Field(default_factory=dict, frozen=True, title="父子组合绑定")
        PeriodDates: tuple[datetime, ...] = Field(min_length=2, frozen=True, title="收益区间边界")

        @field_validator("PeriodDates")
        @classmethod
        def _validate_period_dates(cls, dates):
            periods = pd.DatetimeIndex(dates)
            if periods.hasnans or not periods.is_monotonic_increasing or not periods.is_unique:
                raise ValueError("PeriodDates 必须严格递增")
            return dates

    def _child_ids(self, layer):
        parent = layer.Args.PortfolioID
        children = self.Args.Children.get(parent, {})
        return {
            local_id: children.get(local_id, json.dumps([parent, local_id], ensure_ascii=False))
            for local_id in layer.Args.SectionIDs
        }

    @property
    def NodeLabels(self):
        """返回可传给归因模型的叶子节点原生名称。"""
        return {
            child_id: local_id
            for layer in self.Dependencies.layers
            for local_id, child_id in self._child_ids(layer).items()
            if local_id not in self.Args.Children.get(layer.Args.PortfolioID, {})
        }

    def _validate_bindings(self):
        """校验静态父子绑定并确定母组合。"""
        layers = self.Dependencies.layers
        sections = {layer.Args.PortfolioID: set(layer.Args.SectionIDs) for layer in layers}
        if len(sections) != len(layers):
            raise ValueError("父组合 ID 重复")
        for parent, children in self.Args.Children.items():
            if parent not in sections or not children.keys() <= sections[parent]:
                raise ValueError(f"父子绑定引用了未声明的父组合或本地截面 ID：{parent}")
            if not set(children.values()) <= sections.keys():
                raise ValueError(f"父子绑定引用了未声明的子组合：{parent}")
        child_portfolios = [child for children in self.Args.Children.values() for child in children.values()]
        roots = sections.keys() - set(child_portfolios)
        if len(roots) != 1 or len(set(child_portfolios)) != len(child_portfolios):
            raise ValueError("组合树必须有唯一根节点，每个子组合只允许绑定一次")
        root = next(iter(roots))
        order = [root]
        for parent in order:
            order.extend(self.Args.Children.get(parent, {}).values())
        if len(order) != len(layers):
            raise ValueError("父子绑定存在环或未连接的分支")
        if sections.keys() & self.NodeLabels.keys():
            raise ValueError("父组合 ID 与叶子节点 ID 冲突")
        return root

    def init_compute(self, path, init_data, context):
        """校验完整组合树并初始化各层请求。"""
        requests = super().init_compute(path, init_data, context)
        context.NodeState[self.InstanceID]["root_id"] = self._validate_bindings()
        return requests

    def forward_compute(self, path, fwd_data, context):
        """将连续的收益结束时点请求传给各层。"""
        ends = pd.DatetimeIndex(self.Args.PeriodDates[1:])
        positions = ends.get_indexer(pd.DatetimeIndex(fwd_data.DTs)).tolist()
        if -1 in positions:
            raise ValueError("请求的收益结束时点未在 PeriodDates 中配置")
        if not positions or positions != list(range(positions[0], positions[0] + len(positions))):
            raise ValueError("至少请求一个收益结束时点，所请求时点必须连续且按时间递增")
        return super().forward_compute(path, fwd_data, context)

    def backward_compute(self, path, inputs, context, local_context=None):
        """补齐区间边界和组合树边 ID，返回归因输入长表。"""
        dates = self.Args.PeriodDates
        starts = dict(zip(dates[1:], dates[:-1]))
        frames = {layer.Args.PortfolioID: frame for layer, frame in zip(self.Dependencies.layers, inputs.layers)}
        root = context.NodeState[self.InstanceID]["root_id"]
        if not pd.Index(local_context.DTs).isin(frames[root].end_date).all():
            raise ValueError("母组合缺少所请求区间的权重")

        parts = []
        for layer in self.Dependencies.layers:
            parent = layer.Args.PortfolioID
            frame = frames[parent]
            invested = frame.p_weight.notna() & frame.p_weight.ne(0)
            for local_id, child in self.Args.Children.get(parent, {}).items():
                held = frame.loc[invested & frame.local_id.eq(local_id), "end_date"]
                if not held.isin(frames[child].end_date).all():
                    raise ValueError(f"子组合 {child} 有实际权重但缺少当期层内明细")
            parts.append(frame.assign(
                start_date=frame.end_date.map(starts),
                parent_id=parent,
                child_id=frame.local_id.map(self._child_ids(layer)),
            )[_EDGE_COLUMNS])
        return pd.concat(parts, ignore_index=True)
