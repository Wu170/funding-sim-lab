from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel


class AppSettings(BaseModel):
    env: str = "dev"
    db_url: str = "sqlite:///./funding_sim_lab.sqlite3"


class SimulationSettings(BaseModel):
    step_seconds: int = 60
    default_holding_cycles: int = 2
    fee_bps: float = 5.0
    slippage_bps: float = 3.0


class DataSettings(BaseModel):
    symbols: list[str] = []
    venues: list[str] = []


class PolicySettings(BaseModel):
    mode: str = "llm_assisted"
    top_k_candidates: int = 5
    min_expected_net_pnl: float = 0.0
    max_loss_probability: float = 0.35


class Settings(BaseModel):
    app: AppSettings = AppSettings()
    simulation: SimulationSettings = SimulationSettings()
    data: DataSettings = DataSettings()
    policy: PolicySettings = PolicySettings()


def load_settings(path: str | Path = "config/settings.example.yaml") -> Settings:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Settings.model_validate(raw)
