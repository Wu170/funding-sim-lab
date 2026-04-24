# Architecture

## 核心目标

搭建一个独立于真实交易链路的策略研究与模拟空间，用于：

- 历史/实时数据接入与标准化
- 机会评估（深度/成本/可行性）
- 候选筛选策略实验（规则模型 + AI 辅助）
- 滚动生成模拟持仓数据库
- Shadow 对比与策略收敛验证

**不包含真实资金执行**。所有"交易"均为 paper position。

---

## 主数据流

```
market_snapshots
      │  ingestion/normalization
      ▼
opportunity_snapshots
  (costs / depth feasibility evaluated)
      │
      ▼
policy.decide()          ←── RuleBasedPolicy / ModelPolicy
      │                       (experiment_name, run_tag)
      ▼
candidate_decisions
  (quality_tier A/B, score, notional, depth_feasible)
      │
      ├─────────────────────────────────────────────┐
      ▼                                             ▼
signal_events (baseline)              paper_positions (模拟持仓)
      │                                             │
      ▼                                             ▼
signal_decisions (审批)             realized_pnl / shadow comparison
      │
      ▼
approved signal → paper_positions
```

---

## 分层

### 1. Data Layer
- **market_snapshots** — 原始行情（funding rate, mark price, index price, premium）
- **opportunity_snapshots** — 机会评估结果（depth_feasible, depth_adjusted_pnl_bps, quality_tier）

### 2. Policy Layer
- **`RuleBasedPolicy`** — 基于 `depth_adjusted_pnl_bps` 评分，支持分层过滤（A/B tier）
- **`ModelPolicy`** — 模型策略体 stub，当前 fallback 至 RuleBasedPolicy
- 输出：`CandidateDecision` 列表（含 experiment_name / run_tag 标签）

### 3. Orchestrator Layer
- **`run_simulation_tick`** — 单次模拟 tick：fetch opps → policy.decide() → persist candidate_decisions → (可选) open paper_position → persist simulation_tick
- **`run_simulation_loop`** — 多次 tick 循环，支持 delay

### 4. Signal & Approval Layer
- **signal_events** — baseline 信号来源
- **signal_decisions** — 人工/自动审批记录
- 已审批信号可转为 paper_positions

### 5. Paper Position Layer
- **paper_positions** — 模拟持仓状态机（open / closed / expired）
- **paper_position_events** — 持仓变更审计日志

### 6. Shadow & Report Layer
- **shadow_comparison_report** — signal_events vs candidate_decisions 对比
- **candidate_overlap_report** — Venn 交叉分析
- **decision_vs_paper_report** — 决策实现率 + PnL
- **shadow_summary_report** — 滚动窗口（1d/7d）汇总分析

### 7. Calibration Layer
- **policy_calibration_report** — 离线参数 sweep（24 种配置组合），pure read-only
- Sweep grid: min_pnl ∈ {10,25,50,100} × top_k ∈ {5,10,20} × tiers ∈ {(A,),(A,B)}

### 8. Experiment Tagging
- `candidate_decisions` + `simulation_ticks` 均带 `experiment_name` + `run_tag`
- CLI: `tag-experiment`、`show-policy-experiments`

### 9. Storage Layer
- **schema.py** — SQLAlchemy ORM + `init_db` + 增量 migration（ALTER TABLE，safe to re-run）
- **repository.py** — 所有 DB 读写辅助函数（无业务逻辑）
- SQLite 单机版，DB 路径通过 `--db-url` 覆盖

---

## 数据库表

| 表名 | 关键字段 |
|------|---------|
| `market_snapshots` | ts, exchange, symbol, funding_rate, mark_price |
| `opportunity_snapshots` | ts, canonical_symbol, long/short_exchange, depth_feasible, depth_adjusted_pnl_bps, quality_tier |
| `candidate_decisions` | ts, policy_name, quality_tier, score, experiment_name, run_tag |
| `signal_events` | ts, canonical_symbol, long/short_exchange, signal_type |
| `signal_decisions` | signal_id, decision, decided_at |
| `paper_positions` | canonical_symbol, long/short_exchange, status, realized_pnl_bps |
| `paper_position_events` | position_id, ts, event_type |
| `simulation_ticks` | tick_id, ts, policy_name, candidates_generated, paper_opened, experiment_name, run_tag |

---

## 技术栈

- Python 3.12 + Pydantic 2
- SQLAlchemy 2 (ORM) + SQLite (单机)
- Typer (CLI)
- pytest (测试)
