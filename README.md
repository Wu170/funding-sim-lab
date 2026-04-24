# funding-sim-lab

跨交易所永续合约资金费率策略**研究与模拟**平台。

> **项目边界声明**：本项目仅用于策略研究、模拟回测与 shadow 对比，**不包含任何真实资金执行逻辑**。所有"交易"均为 paper position（模拟持仓），不与任何真实交易所账户交互。

---

## 主闭环

```
market_snapshots
      │
      ▼
opportunity_snapshots   ←─ 深度/成本/可行性评估
      │
      ▼
policy.decide()         ←─ RuleBasedPolicy / ModelPolicy
      │
      ▼
candidate_decisions     ←─ 评分 + 分层 + 持仓建议（含实验标签）
      │
      ├──────────────────────────────────────────────────┐
      ▼                                                  ▼
signal_events (baseline)                    paper_positions (模拟持仓)
      │                                                  │
      ▼                                                  ▼
signal_decisions (审批)              shadow_comparison / calibration
      │
      ▼
approved → paper_positions
```

所有数据持久化至本地 SQLite（`funding_sim_lab.sqlite3`）。

---

## 目录结构

```
src/funding_sim_lab/
├── agent/              # LLM 辅助策略体 (base + llm_policy)
├── calibration/        # 离线参数 sweep (policy_calibration)
├── costs/              # 手续费 / 滑点模型
├── data/               # snapshot 工具
├── ingestion/          # 数据接入层
├── modeling/           # 模型训练辅助
├── monitor/            # 监控工具
├── normalization/      # 标准化层
├── orchestrator/       # runner.py — 模拟 tick/loop 编排
├── paper/              # paper position 辅助
├── pipelines/          # rollout 管道
├── policy/             # base / rule_policy / model_policy
├── reports/            # shadow_comparison / shadow_summary
├── shadow/             # shadow runner
├── signals/            # signal_events / signal_decisions
├── simulator/          # environment
├── storage/            # schema.py (ORM) + repository.py (所有 DB 操作)
├── training/           # 训练数据生成
├── universe/           # 交易对 universe
├── cli.py              # 所有 CLI 命令（Typer）
└── settings.py         # 配置加载（YAML + 环境变量）
```

---

## 快速开始

```bash
# 1. 安装依赖
pip install -e ".[dev]"

# 2. 初始化数据库
python scripts/init_sqlite.py

# 3. 运行一次模拟 tick（仅读取已有 opportunity_snapshots）
funding-sim-lab run-simulation-tick

# 4. 连续运行 5 次模拟循环
funding-sim-lab run-simulation-loop --iterations 5

# 5. 查看 shadow 对比（24h 窗口）
funding-sim-lab shadow-summary-report --window 1d

# 6. 查看 shadow 对比（7d 窗口）
funding-sim-lab shadow-summary-report --window 7d

# 7. 策略参数 sweep（离线，不写 DB）
funding-sim-lab policy-calibration-report

# 8. 查看已注册实验标签
funding-sim-lab show-policy-experiments
```

---

## 架构分层

| 层级 | 模块 | 职责 |
|------|------|------|
| **数据层** | `storage/schema.py`, `storage/repository.py` | ORM 表定义、迁移、所有读写辅助函数 |
| **接入层** | `ingestion/`, `data/` | market_snapshots、opportunity_snapshots 接入 |
| **标准化层** | `normalization/` | 跨交易所数据格式统一 |
| **成本层** | `costs/` | 手续费 / 滑点 / 冲击成本 |
| **策略层** | `policy/` | `RuleBasedPolicy`（规则）、`ModelPolicy`（模型，stub）|
| **编排层** | `orchestrator/runner.py` | `run_simulation_tick` / `run_simulation_loop` |
| **信号层** | `signals/` | signal_events + signal_decisions（审批流） |
| **Paper 层** | `paper/` | paper_positions 开/平/状态更新 |
| **Shadow 层** | `shadow/`, `reports/shadow_comparison.py` | shadow runner + 三组对比报告 |
| **汇总报告层** | `reports/shadow_summary.py` | 滚动窗口汇总（1d/7d） |
| **校准层** | `calibration/policy_calibration.py` | 离线参数 sweep，pure read-only |
| **CLI 层** | `cli.py` | 所有命令入口，通过 `--db-url` 覆盖数据库路径 |

---

## CLI 命令速查

### 数据接入 & 快照

| 命令 | 说明 |
|------|------|
| `ingest-market-snapshot` | 接入市场快照 |
| `ingest-opportunity-snapshot` | 接入机会快照 |
| `show-opportunity-snapshots` | 查看机会快照 |

### 模拟编排

| 命令 | 说明 |
|------|------|
| `run-simulation-tick` | 执行一次模拟 tick |
| `run-simulation-loop` | 执行多次模拟循环（`--iterations N`） |
| `show-simulation-ticks` | 查看历史 tick 记录 |

### 策略决策

| 命令 | 说明 |
|------|------|
| `decide-candidates-once` | 手动触发一次候选决策 |
| `show-candidate-decisions` | 查看候选决策记录 |

### 信号 & 审批

| 命令 | 说明 |
|------|------|
| `show-pending-signals` | 查看待审批信号 |
| `approve-signal` | 审批通过信号 |
| `reject-signal` | 拒绝信号 |
| `acknowledge-signal` | 确认信号 |
| `signal-decision-report` | 信号决策统计报告 |
| `show-approved-signals` | 查看已审批信号 |
| `execute-approved-signals` | 将已审批信号转为 paper position |
| `execution-report` | 执行报告 |

### Paper 持仓

| 命令 | 说明 |
|------|------|
| `show-paper-positions` | 查看模拟持仓 |
| `close-paper-position` | 关闭指定模拟持仓 |

### Shadow 对比 & 报告

| 命令 | 说明 |
|------|------|
| `shadow-comparison-report` | 信号 vs 候选决策对比 |
| `candidate-overlap-report` | Venn 交叉分析 |
| `decision-vs-paper-report` | 决策 → 持仓实现率 |
| `shadow-summary-report` | **滚动窗口汇总（1d/7d）** |
| `policy-calibration-report` | **离线参数 sweep** |
| `show-policy-experiments` | **查看实验标签** |
| `tag-experiment` | **为 tick 打实验标签** |

---

## 数据库表

| 表名 | 说明 |
|------|------|
| `market_snapshots` | 原始行情快照 |
| `opportunity_snapshots` | 机会评估快照（含深度/成本） |
| `candidate_decisions` | 策略层输出候选（含实验标签） |
| `signal_events` | 信号事件（baseline 来源） |
| `signal_decisions` | 审批决策记录 |
| `paper_positions` | 模拟持仓 |
| `paper_position_events` | 持仓事件审计日志 |
| `simulation_ticks` | 模拟 tick 记录（含实验标签） |

---

## 实验标签

每条 `candidate_decision` 和 `simulation_tick` 记录均带有：

- `experiment_name`：实验名称（默认 `"default"`）
- `run_tag`：运行标识（默认空字符串）

通过 `--experiment-name` 和 `--run-tag` 选项在 `run-simulation-tick` / `run-simulation-loop` 中指定，或用 `tag-experiment` 命令事后打标。

---

## 配置

`config/settings.example.yaml` — 复制为 `config/settings.yaml` 并修改：

```yaml
app:
  db_url: "sqlite:///./funding_sim_lab.sqlite3"
  log_level: "INFO"
```

所有 CLI 命令支持 `--db-url` 参数临时覆盖数据库路径，无需修改配置文件。

---

## 测试

```bash
pytest -q
```

当前测试覆盖：策略层（RuleBasedPolicy/ModelPolicy）、编排器（tick/loop）、所有 shadow 报告、所有 CLI 命令、实验标签流程。
