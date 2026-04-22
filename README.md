# funding-sim-lab

一个用于 **跨交易所永续合约资金费率策略研究** 的离线模拟仓库。

## 目标

这个仓库不直接接真实下单链路，而是先搭一个独立的“模拟空间”：

- 接入历史 + 实时永续合约市场数据
- 生成统一的 market snapshot
- 在仿真环境中推进时间
- 让 AI / 策略模型输出候选筛选与持仓决策
- 自动生成持续滚动的模拟数据库
- 后续与现有筛选链做 shadow 对比，再决定是否接主链

## 当前目录

```text
funding-sim-lab/
├─ config/
│  └─ settings.example.yaml
├─ docs/
│  └─ architecture.md
├─ scripts/
│  └─ init_sqlite.py
├─ src/funding_sim_lab/
│  ├─ agent/
│  │  ├─ base.py
│  │  └─ llm_policy.py
│  ├─ data/
│  │  └─ snapshot.py
│  ├─ pipelines/
│  │  └─ rollout.py
│  ├─ simulator/
│  │  └─ environment.py
│  ├─ storage/
│  │  └─ schema.py
│  ├─ cli.py
│  └─ settings.py
├─ tests/
├─ .gitignore
└─ pyproject.toml
```

## 快速开始

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python scripts/init_sqlite.py
funding-sim-lab list-connectors
funding-sim-lab seed-market-data --hours 24
funding-sim-lab backfill-funding --exchange mock --symbols BTCUSDT --symbols ETHUSDT --limit 20
funding-sim-lab count-market-data
funding-sim-lab show-market-data --limit 5
funding-sim-lab demo
```

## 架构

本仓库把数据接入拆成四层，可插拔多交易所：

1. **Connector Layer** — `ingestion/base.py` 定义 `ExchangeConnector` 抽象接口；`ingestion/connectors/` 下提供 `mock`、`demo` 两个可运行连接器，以及 `binance`、`okx`、`bybit`、`bitget`、`gate`、`hyperliquid` 六个 stub。所有 connector 通过 `ingestion/registry.py` 注册与查找。
2. **Normalization Layer** — `normalization/market.py` 把任意 connector 返回的 `RawFundingEvent` 归一化成 canonical `MarketSnapshot`（含 `canonical_symbol`/`venue_symbol`/`contract_type` 等）；symbol 映射集中在 `normalization/symbols.py`。
3. **Storage Layer** — SQLite 表：`raw_funding_events`（保留原始 payload 与 `(exchange, venue_symbol, ts)` 唯一约束）、`exchange_instruments`（合约元数据）、`market_snapshots`（归一化训练输入，唯一键 `(ts, exchange, venue_symbol)`）、`ingestion_runs`（每次采集任务的元数据）。
4. **Training Input Layer** — `pipelines/rollout.py` 只依赖 canonical 字段，按 `canonical_symbol` 聚合多交易所 snapshot 并枚举跨所 pair；上层完全不感知交易所私有字段。

> 当前仓库不接真实交易所 API。`mock` / `demo` connector 完全可运行，其他六个都是 stub：注册、可被列出，但调用 `fetch_funding_history` 会返回 `status=stub`，便于后续逐个替换为真实 HTTP 实现。

## 下一步建议

1. 先把历史 funding / mark / index / premium 数据落到 `market_snapshots`
2. 做按分钟或按 funding 结算点推进的仿真器
3. 先让策略体输出结构化候选，不接真实交易
4. 连续 shadow 跑几周，对比当前筛选器
