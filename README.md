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
funding-sim-lab demo
```

## 下一步建议

1. 先把历史 funding / mark / index / premium 数据落到 `market_snapshots`
2. 做按分钟或按 funding 结算点推进的仿真器
3. 先让策略体输出结构化候选，不接真实交易
4. 连续 shadow 跑几周，对比当前筛选器
