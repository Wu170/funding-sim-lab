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

## Connector capability matrix & reference connector

每个 connector 都在 `ingestion/capabilities.py` 声明能力元数据（`status`、`supports_funding_history`、`funding_interval_mode`、`requires_auth` 等）。`backfill-funding` 先走 capability 预检，再决定是否调用 connector。

* `mock`, `demo` → `status=mock`（确定性本地数据）
* `binance` → `status=reference`（USDT-M 公共 `/fapi/v1` 路径；实现在 `ingestion/connectors/binance.py`，基于通用模板 `connectors/template.py`；HTTP 通过 `_http_get` hook，测试里 monkeypatch）
* `okx` → `status=reference`（USDT/USDC-margined SWAP，`/api/v5/public/instruments` + `/api/v5/public/funding-rate-history`；实现在 `ingestion/connectors/okx.py`；同样基于 `HttpConnectorTemplate`）。OKX 的 `instId`（如 `BTC-USDT-SWAP`）在连接器内部与 canonical `BTCUSDT` 做双向映射；funding 历史 payload 不含 mark/index price，所以这两个字段在 snapshot 里标为 placeholder
* `bybit` → `status=reference`（linear USDT/USDC perps，`/v5/market/instruments-info` + `/v5/market/funding/history` + `/v5/market/tickers`）。`symbol` 即 canonical；ticker 接口补齐 `mark_price / index_price / open_interest / volume_24h / bid_ask_spread_bps / next_funding_time`，但这些字段**只贴到每个 symbol 最新一条 funding event** 上（ticker 是当前时点快照，旧 funding 点没有对应的 point-in-time 值），历史行继续保持 placeholder，避免假装有真实值
* `bitunix` → `status=reference`（USDT/USDC linear perps，`/api/v1/futures/market/{trading_pairs,get_funding_rate_history,tickers,funding_rate}`）。`symbol` 即 canonical；**funding-history payload 每行自带 `markPrice`**，所以 `mark_price` 在所有历史行上都是真实值（其他三家只能补到最新行或完全缺失）；当前 `funding_rate` 接口提供**按合约变动的** `fundingInterval`，连接器按 symbol 回填 `funding_interval_hours`；`volume_24h` 和 `next_funding_time` 只补到最新行。没有公开 open-interest / index-price 接口，这两项始终为 placeholder
* `bitget`, `gate`, `hyperliquid` → `status=stub`（只在 registry/capabilities 注册，实际调用被 capability gate 拒绝）

新增一个交易所只需三步：填 `ConnectorCapability`、继承 `HttpConnectorTemplate`、实现 `_instruments_endpoint` / `_funding_history_endpoint` / `_to_instruments` / `_to_raw_events`，上层 backfill / normalization / training 不需要改动。

### 质量元数据

归一化层（`normalization_version=v3_quality_metadata`）会在每条 `market_snapshots` 上写入：

* `source_type` — `mock` / `demo` / `real_api` / `synthetic_fill`（由 capability status 推导）
* `field_completeness_score` — 跟踪字段中真实值占比（0..1）
* `placeholder_fields_json` — 此行里被默认填充的字段名列表
* `normalization_version` — 规范化算法版本，便于未来回填

这样训练时可以区分 “真实但字段不全” 和 “完全 mock”，而不是只用一个 `is_placeholder_data` 布尔。

### 通用 backfill CLI

```bash
funding-sim-lab list-connectors
funding-sim-lab list-connector-capabilities
funding-sim-lab backfill-funding --exchange mock --symbols BTCUSDT --symbols ETHUSDT --limit 20
funding-sim-lab show-ingestion-runs --limit 5
```

`backfill-funding` 输出摘要包含 `source_type`、`inserted_raw`、`inserted_snapshots`、`skipped_duplicates`、`placeholder_field_count`。不支持的交易所会返回 `status=unsupported` 并记录到 `ingestion_runs`。

## 从 market snapshots 构造 training samples

`market_snapshots` 是归一化后的“原始观测”。上层训练用的样本通过 `training` 模块构造：对同一 `canonical_symbol` 枚举跨交易所 (long, short) 配对 → 生成特征 → 用未来 1/2/3/4 个 funding 周期的 snapshot 计算简化净 PnL 标签 → 写入 `training_samples`。

```bash
funding-sim-lab seed-market-data --hours 48
funding-sim-lab build-training-samples --lookahead-cycles 4 --alignment-tolerance-seconds 3600
funding-sim-lab count-training-samples
funding-sim-lab show-training-samples --limit 5
```

### 方向语义（统一）

- `funding_edge = funding_rate_short - funding_rate_long`；`funding_edge_bps = funding_edge × 10_000`。正值代表长仓付资金费、该 pair 每 cycle 收取。
- `label_net_pnl_k = Σ notional × funding_edge(t_k) − cost`，与 `funding_edge` 同号、方向一致。
- `funding_diff = -funding_edge` 作为历史兼容字段保留，训练时请统一使用 `funding_edge`。

### 时间对齐

- 跨所当前配对和未来标签查找都使用 **nearest-within-tolerance** 策略，窗口由 `--alignment-tolerance-seconds` 控制（默认 `0` = 精确匹配，与 v1 行为一致）。
- 建议对真实数据使用 30 分钟到 1 小时容忍窗口；mock/demo 完全对齐，因此 0 即可。

### 元数据与版本

每条样本额外持久化：`alignment_method`、`alignment_tolerance_seconds`、`label_horizon_count`、`is_placeholder_data`（mock/demo 为 true）、`feature_version`（当前 `v2_funding_edge`）、`label_version`（当前 `v2_tolerance_aligned`）。训练时用这些字段区分新旧样本、真实/占位数据。

### 样本质量评分 / 过滤 / 分桶（v1）

每个 training sample 都会同时计算 **pair-level quality**，结果落在 `training_samples` 表里并可通过 CLI 过滤。评分基于 `market_snapshots` 写入的 `source_type` / `field_completeness_score` / `placeholder_fields_json`，公式完全可解释（参见 `src/funding_sim_lab/training/quality.py`）：

```
base   = min(long_completeness, short_completeness)      # 0~1
score  = base
score += 0.15   两侧都是 source_type=real_api
score += 0.15   两侧都有真实 mark_price
score += 0.10   两侧都有真实 volume_24h
score += 0.15   两侧都有真实 open_interest
score += 0.10   两侧都有真实 bid_ask_spread_bps
score *= 0.5    任一侧不是 real_api（mock/demo 惩罚）
score -= 0.05   两侧 placeholder 合计 ≥ 8
score  = clip(score, 0, 1)
```

分桶：`score ≥ 0.50` → **high**，`≥ 0.25` → **medium**，否则 **low**。

每条样本写入这些列：`long/short_field_completeness_score`、`long/short_source_type`、`long/short_placeholder_count`、`pair_quality_score`、`quality_bucket`、`is_real_real_pair`、`has_mark_price_both`、`has_volume_both`、`has_open_interest_both`、`has_spread_both`、`quality_version`、`quality_reason_json`（完整加减分明细，便于审计）。

构建时按质量过滤：

```bash
funding-sim-lab build-training-samples \
    --lookahead-cycles 4 --alignment-tolerance-seconds 3600 \
    --min-quality-score 0.3 --require-real-real
```

查看高质量真实样本：

```bash
funding-sim-lab show-training-samples --quality-bucket high --real-real-only --limit 10
funding-sim-lab training-quality-report
```

`training-quality-report` 输出总数、high/medium/low 数量、每种 (long, short) pair 的平均质量、每个交易所在 long+short 两侧的平均质量排名，以及 real_real / mark_both / volume_both / open_interest_both / spread_both 计数。

## 多交易所 Open Interest / Market Metrics 回补

`funding history` endpoints 基本都不带 OI/volume/spread/mark/index。要让训练样本里真正出现"双边都有 OI/volume/mark/spread"的 pair，我们另外一条 pipeline 专门拉**当前时刻 (current-ts) 的市场指标快照**并写回 canonical `market_snapshots`：

```bash
funding-sim-lab backfill-market-metrics --exchange bybit   --symbols BTCUSDT ETHUSDT
funding-sim-lab backfill-market-metrics --exchange binance --symbols BTCUSDT ETHUSDT
funding-sim-lab backfill-market-metrics --exchange okx     --symbols BTCUSDT ETHUSDT
funding-sim-lab backfill-market-metrics --exchange bitunix --symbols BTCUSDT ETHUSDT
```

各家真实拿到的字段（`list-connector-capabilities` 里的 `supports_*` 字段如实标注）：

| exchange | OI current | OI history | mark/index | volume | spread | funding_rate |
|---|---|---|---|---|---|---|
| bybit   | ✅ 单次 `/v5/market/tickers` 全取 | ✅ `/v5/market/open-interest?intervalTime=1h` | ✅/✅ | ✅ turnover24h | ✅ bid1/ask1 | ✅ |
| binance | ✅ `/fapi/v1/openInterest` | ✅ `/futures/data/openInterestHist?period=1h` | ✅ premiumIndex / ✅ | ✅ ticker/24hr | ✅ bookTicker | ✅ |
| okx     | ✅ `/api/v5/public/open-interest` | ✅ `/api/v5/rubik/stat/contracts/open-interest-volume?period=1H`（ccy 级） | ✅ mark-price / ❌ 该端点没 idxPx | ✅ market/ticker | ✅ bidPx/askPx | ✅ |
| bitunix | ❌ 无公开 OI 端点 | ❌ | ✅ / ❌ | ✅ quoteVol | ❌ 无公开盘口 | ✅ |

**重要**：bitunix 的 OI / index / spread 如实保留为 `placeholder_fields_json` 里的 placeholder，**不伪造**。capability matrix 里 `bitunix.supports_open_interest_current=False` / `supports_open_interest_history=False`。

### Schema 变化（v3 + v4）

`training_samples` 的派生特征（全部进入 `modeling.FEATURE_COLUMNS`）：

**v3 — pair-level 截面特征**：
- `open_interest_diff` = `oi_long - oi_short`
- `open_interest_ratio` = `oi_long / oi_short`
- `volume_ratio` = `volume_long / volume_short`
- `mark_index_basis_long/short` = `(mark - index) / index`（index==0 时为 null）
- `basis_diff` = `basis_long - basis_short`

**v4 — OI change 时序特征**（依赖 OI history）：
- `oi_change_1h_long/short/diff_1h`
- `oi_change_8h_long/short/diff_8h`

任意一边原始字段缺失时该特征为 `null`，modeling loader 按 0 填充，不污染模型。

### OI history backfill pipeline

独立的 `backfill-open-interest` 命令负责把历史 OI 对齐回写到 canonical `market_snapshots`：

```bash
funding-sim-lab backfill-open-interest --exchange binance --symbols BTCUSDT ETHUSDT --limit 500 --alignment-tolerance-seconds 3600
funding-sim-lab backfill-open-interest --exchange okx     --symbols BTCUSDT ETHUSDT --limit 500
funding-sim-lab backfill-open-interest --exchange bybit   --symbols BTCUSDT ETHUSDT --limit 500
```

管道步骤：
1. `connector.fetch_open_interest_history` 拉公共端点返回 `RawOpenInterestPoint` 时间序列。
2. 写入新表 `raw_open_interest_events`（按 `(exchange, venue_symbol, ts)` 去重）。
3. 对每条 funding-history `market_snapshots` 行按容差（默认 1h）取最近的 OI 点，**仅当 `open_interest` 当前为 NULL 时写入**，并更新 `placeholder_fields_json` 和 `field_completeness_score`。
4. 输出摘要：`inserted_raw` / `fetched_points` / `matched_snapshots` / `updated_snapshots` / `unmatched_points` / `completeness_gain`。

### 已知结构性限制

`backfill-market-metrics` 写的是**当前时刻**快照，`backfill-open-interest` 才是**历史时序**。OKX 的 OI history 在 ccy 级（不区分 USDT/USDC perp），在同 ccy 多 perp 场景下会映射到同一条序列；后续若需要 instId 级别粒度需要等待公共端点开放。bitunix 目前没有公开 OI 端点，老实标注 `supports_open_interest_history=False`。

## 成本模型校准（cost model calibration, v1）

`costs/` 模块把原来散落在 `training.features.FEE_BPS_ONE_WAY` 和
`_spread_cost_bps` 里的"4 bps × 2"隐式假设提取成**显式、可切换**的 profile
体系，并把它接进 label 生成管道。label 不再是 `funding_pnl − 固定 8 bps`，
而是 `funding_pnl − cost_profile(long_exchange, short_exchange, notional,
spread, volume).total_cost`。

### Profile 列表

| profile | fee assumption | slippage | 用途 |
|---|---|---|---|
| `naive_fixed` | **2 bps per side per action**（round-trip 8 bps，保持和 v0 完全一致） | 0 | 向后兼容的 legacy baseline |
| `vip0_taker` | 各交易所真实 VIP0 taker：binance 5 / bybit 5.5 / okx 5 / bitunix 6 bps | √-impact, α=0.3 on 100k ref | 诚实的散户下限 |
| `mixed_maker_taker` | 50% maker (2 bps) / 50% taker（上面那组）| α=0.3, base halved | 耐心执行的现实值 |
| `maker_bias` | 80% maker / 20% taker | α=0.2, base 0.1 bps | 乐观上限（不建模 fill 风险）|

可以用 `funding-sim-lab show-cost-profile [--profile NAME]` 打印完整参数。

### Label pipeline 接入

`training.labels.compute_labels` 现在接受 `cost_profile` + `notional` +
`long_snapshot/short_snapshot`，并在每个样本上写入：

- `label_total_cost`（美元）
- `label_cost_profile`（字符串，例如 `vip0_taker`）
- `label_cost_version`（`v1`）
- `label_notional`
- `label_funding_pnl_{1,2,3,4}_cycle(s)`（去掉 cost 的**纯 funding PnL**，用于跨 profile 复用）

跨 profile 重算非常便宜：`compare-cost-profiles` 用持久化的 `label_funding_pnl_*`
+ `compute_trade_cost(new_profile, ...)` 就能算出每个样本在任何 profile
下的新 `net_pnl`，不需要重建 DB。

### Notional 模式

`build-training-samples` 新增两个 CLI 开关：

- `--notional` (默认 10_000)
- `--notional-mode fixed|quality_scaled`
  - `fixed`：所有样本同一 notional
  - `quality_scaled`：`effective = notional × clamp(pair_quality_score, 0.25, 1.0)`，低质量 pair 用更小 notional

### 新 CLI

```bash
funding-sim-lab show-cost-profile                         # 列出全部 profile
funding-sim-lab show-cost-profile --profile vip0_taker    # 单个 profile 详情
funding-sim-lab build-training-samples \
    --lookahead-cycles 4 --alignment-tolerance-seconds 3600 \
    --cost-profile vip0_taker --notional 10000 --notional-mode fixed
funding-sim-lab compare-cost-profiles --horizon-cycles 2  # 四个 profile 并排对比
```

### 观测到的结构性结论

在当前 504 pair × 4 交易所的真实数据上（2 cycles horizon，notional=10k）：

| profile | mean_cost | mean_net_pnl | positive_rate | top_10_avg_pnl |
|---|---|---|---|---|
| `maker_bias` | $10.9 | −$10.9 | **0.000** | −$9.90 |
| `naive_fixed` | $8.0 | −$8.0 | **0.000** | −$6.98 |
| `mixed_maker_taker` | $15.25 | −$15.25 | **0.000** | −$14.28 |
| `vip0_taker` | $22.5 | −$22.5 | **0.000** | −$21.58 |

即便在最便宜的 `maker_bias` 下，最好的单笔 funding_pnl 也只有约 $4.2，而最低 round-trip
成本是 $10.9 —— 意味着**不存在任何成本假设能把这批 504 pair 里的 funding edge 推到正收益**。
这是数据本身的结构性事实，不是模型或特征不够。

## 训练一版 baseline 并评估 top-k 真实收益

`modeling/` 模块里封装了最小可运行的 baseline 训练流水线。它从 `training_samples` 读取特征、按时间顺序切 80/20、用 `pair_quality_score` 作 `sample_weight`、训练 `LogisticRegression` 或 `HistGradientBoostingClassifier`，然后不仅输出 ROC/PR/accuracy，还会把样本按预测分数降序排序、看 **top-10 / 20 / 50** 的真实 `label_net_pnl_2_cycles` 平均值、正收益比例和分类命中率（这才是实际下单关心的指标）。

### 目标

- 默认分类目标：`label_positive_2_cycles`（PnL > 0）。**注意**：真实数据里 funding edge 经常打不过 8 bps 的 round-trip 费用，这个标签会全 0，baseline 没法训，这是真实的交易事实。
- 推荐目标：`label_pnl_above_median_2_cycles` — 在运行时把当前样本池按 `label_net_pnl_2_cycles` 的中位数切成两半（50/50 二分类）。这是个**相对排名**任务，正是 top-k 下单要解决的核心问题，能在真实数据上训练出有用的模型。
- 其它可选：`label_positive_{1,3,4}_cycle(s)` 和同名 median-split 版本。

### 命令

```bash
# 默认：logistic 回归 + sample_weight = pair_quality_score
funding-sim-lab train-baseline --target label_pnl_above_median_2_cycles --real-real-only
# 质量过滤（mid+）
funding-sim-lab train-baseline --target label_pnl_above_median_2_cycles --real-real-only --min-quality-score 0.25
# HGBT
funding-sim-lab train-baseline --target label_pnl_above_median_2_cycles --model hgbt --real-real-only
# 关掉 sample_weight 对照
funding-sim-lab train-baseline --target label_pnl_above_median_2_cycles --real-real-only --no-use-sample-weight

# 在 holdout 上用最新模型重新评估
funding-sim-lab evaluate-baseline

# 一次跑 A/B/C 三种过滤下的对照实验
funding-sim-lab compare-baselines --target label_pnl_above_median_2_cycles
```

产物写到 `artifacts/models/` 下，文件命名是 `{target}__{model}__{utc_ts}.joblib/.json`，同时维护 `latest.joblib` / `latest.json` 方便 `evaluate-baseline` 默认读取。

### 评估输出

- **ML 指标**：ROC AUC / PR AUC / accuracy / precision / recall / positive_rate
- **交易端指标**：对每个 `k ∈ {10, 20, 50}`，按预测分数排序的 top-k 样本的 `avg_pnl` / `sum_pnl` / `positive_pnl_fraction` / `classification_hit_rate`。这才是"如果我实际只对模型最看好的 k 条下单，能不能赚"的直接度量。

### 简化假设

- 单笔 notional = 10,000
- 单边 fee = 4 bps；`spread_cost_bps_est = avg(spread_long, spread_short) + 2 × fee`
- 每个持仓周期 PnL = `notional × (funding_rate_short − funding_rate_long)`（在未来时间点上取）
- `net_pnl_k = sum(cycle_pnl for k cycles) − notional × spread_cost_bps_est / 10_000`（成本只扣一次）
- 若任一未来 cycle 对齐失败（缺 snapshot 或超出 tolerance），则该 horizon 以后的 label 标 `None`
- `label_best_holding_cycles` = 在非空 horizon 中 `net_pnl` 最大者

## 下一步建议

1. 先把历史 funding / mark / index / premium 数据落到 `market_snapshots`
2. 做按分钟或按 funding 结算点推进的仿真器
3. 先让策略体输出结构化候选，不接真实交易
4. 连续 shadow 跑几周，对比当前筛选器
