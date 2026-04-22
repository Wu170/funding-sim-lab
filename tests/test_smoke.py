from funding_sim_lab.pipelines.rollout import run_demo_rollout


def test_demo_rollout_runs() -> None:
    result = run_demo_rollout()
    assert "selected_symbol" in result
    assert "simulated_net_pnl_after_1_cycle" in result
