# Architecture

## 核心目标
搭一个独立于当前真实交易链路的模拟空间，用于：

- 历史/实时数据回放
- 候选筛选策略实验
- AI / 规则模型混合决策
- 持续滚动生成模拟数据库
- 后续 shadow 对比与策略晋升

## 分层

### 1. Data Layer
- market_snapshots
- candidate_decisions
- simulated_trades
- rollout_events

### 2. Simulation Layer
- 时间推进
- funding 结算
- basis / premium 漂移
- 手续费 / 滑点 / 冲击成本
- 持仓状态更新

### 3. Policy Layer
- 规则模型
- LLM 辅助策略体
- 输出结构化候选排名与持仓建议

### 4. Evaluation Layer
- 净收益
- 多周期收益
- 亏损概率
- 最大回撤
- 命中率 / 拒绝率
- 与现有筛选器的 shadow 对比

## 首批落地
先做 SQLite 单机版，能连续跑通：
snapshot -> rank -> open sim trade -> advance -> settle funding -> close -> persist events
