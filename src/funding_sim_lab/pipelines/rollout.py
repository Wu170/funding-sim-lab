from __future__ import annotations

from datetime import datetime, timezone

from funding_sim_lab.agent.llm_policy import DemoPolicyAgent
from funding_sim_lab.simulator.environment import FundingSimulationEnvironment


def run_demo_rollout() -> dict:
    observations = [
        {
            "symbol": "BTCUSDT",
            "long_venue": "okx",
            "short_venue": "bitunix",
            "funding_edge": 0.0009,
            "cost_bps": 3.2,
            "expected_net_pnl_2_cycles": 14.5,
            "loss_probability": 0.16,
            "recommended_holding_cycles": 2,
        },
        {
            "symbol": "ETHUSDT",
            "long_venue": "binance",
            "short_venue": "okx",
            "funding_edge": 0.0004,
            "cost_bps": 2.8,
            "expected_net_pnl_2_cycles": 6.1,
            "loss_probability": 0.23,
            "recommended_holding_cycles": 1,
        },
    ]

    agent = DemoPolicyAgent()
    env = FundingSimulationEnvironment()

    ranked = agent.rank_candidates(observations)
    best = ranked[0]

    trade = env.open_trade(
        symbol=best.symbol,
        long_venue=best.long_venue,
        short_venue=best.short_venue,
        open_price_long=100.0,
        open_price_short=100.4,
        holding_cycles=best.recommended_holding_cycles,
    )
    env.settle_cycle(trade, long_funding=0.0001, short_funding=0.0008, notional=10000.0)

    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "selected_symbol": best.symbol,
        "selected_pair": f"{best.long_venue} / {best.short_venue}",
        "expected_net_pnl_2_cycles": best.expected_net_pnl_2_cycles,
        "simulated_net_pnl_after_1_cycle": trade.net_pnl(),
        "events": trade.events,
    }
