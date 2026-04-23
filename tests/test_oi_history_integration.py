"""Integration: verify OI history backfill populates both sides of a pair and
drives `has_open_interest_both` + oi_change_* features."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from funding_sim_lab.ingestion.connectors.binance import BinanceReferenceConnector
from funding_sim_lab.ingestion.connectors.bybit import BybitReferenceConnector
from funding_sim_lab.ingestion.service import (
    backfill_funding,
    backfill_open_interest,
)
from funding_sim_lab.ingestion.types import (
    InstrumentInfo,
    RawFundingEvent,
    RawOpenInterestPoint,
)
from funding_sim_lab.storage.repository import fetch_training_samples
from funding_sim_lab.storage.schema import init_db
from funding_sim_lab.training import build_training_samples


@pytest.fixture()
def db_url() -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
    tmp.close()
    url = f"sqlite:///{tmp.name}"
    init_db(url)
    yield url
    Path(tmp.name).unlink(missing_ok=True)


def _fe(ex, sym, ts, rate):
    return RawFundingEvent(
        exchange=ex, venue_symbol=sym, ts=ts, funding_rate=rate,
        mark_price=None, index_price=None,
    )


def _oi_series(ex, sym, values):
    """Emit 1-hour spaced RawOpenInterestPoint rows starting at T0."""
    base = "2024-01-01T"
    pts = []
    for i, v in enumerate(values):
        hh = f"{i:02d}"
        pts.append(
            RawOpenInterestPoint(
                exchange=ex, venue_symbol=sym,
                ts=f"{base}{hh}:00:00+00:00", open_interest=v,
            )
        )
    return pts


class _StubBinance(BinanceReferenceConnector):
    is_stub = False

    def fetch_instruments(self):
        return [
            InstrumentInfo(
                exchange="binance", venue_symbol="BTCUSDT",
                canonical_symbol="BTCUSDT", base_asset="BTC",
                quote_asset="USDT", settle_asset="USDT",
            )
        ]

    def fetch_funding_history(self, symbols, limit=100, end_time=None):
        return [
            _fe("binance", "BTCUSDT", "2024-01-01T00:00:00+00:00", 0.0001),
            _fe("binance", "BTCUSDT", "2024-01-01T08:00:00+00:00", 0.0002),
        ]

    def fetch_open_interest_history(self, symbols, limit=100, end_time=None):
        # Rising series.
        return _oi_series("binance", "BTCUSDT", [100, 110, 115, 120, 122, 125, 128, 130, 135])


class _StubBybit(BybitReferenceConnector):
    is_stub = False

    def fetch_instruments(self):
        return [
            InstrumentInfo(
                exchange="bybit", venue_symbol="BTCUSDT",
                canonical_symbol="BTCUSDT", base_asset="BTC",
                quote_asset="USDT", settle_asset="USDT",
            )
        ]

    def fetch_funding_history(self, symbols, limit=100, end_time=None):
        return [
            _fe("bybit", "BTCUSDT", "2024-01-01T00:00:00+00:00", 0.0003),
            _fe("bybit", "BTCUSDT", "2024-01-01T08:00:00+00:00", 0.00005),
        ]

    def fetch_open_interest_history(self, symbols, limit=100, end_time=None):
        # Falling series — different dynamics than binance.
        return _oi_series("bybit", "BTCUSDT", [500, 480, 470, 460, 455, 450, 445, 440, 430])


def test_oi_backfill_lifts_has_open_interest_both_and_oi_changes(db_url: str) -> None:
    # Step 1: funding backfill on both venues -> snapshots exist with OI=NULL.
    backfill_funding(
        db_url=db_url, exchange="binance", symbols=["BTCUSDT"], limit=10,
        connector=_StubBinance(),
    )
    backfill_funding(
        db_url=db_url, exchange="bybit", symbols=["BTCUSDT"], limit=10,
        connector=_StubBybit(),
    )

    # Before OI backfill: training samples should have has_open_interest_both=0.
    build_training_samples(
        db_url=db_url, lookahead_cycles=1,
        alignment_tolerance_seconds=3600,
    )
    before = fetch_training_samples(db_url=db_url, limit=100)
    assert before, "expected training pairs before OI backfill"
    before_has_oi = sum(1 for s in before if s.get("has_open_interest_both"))
    assert before_has_oi == 0

    # Step 2: OI history backfill — tolerance 1h.
    r1 = backfill_open_interest(
        db_url=db_url, exchange="binance", symbols=["BTCUSDT"],
        connector=_StubBinance(), alignment_tolerance_seconds=3600,
    )
    r2 = backfill_open_interest(
        db_url=db_url, exchange="bybit", symbols=["BTCUSDT"],
        connector=_StubBybit(), alignment_tolerance_seconds=3600,
    )
    assert r1["updated_snapshots"] >= 2
    assert r2["updated_snapshots"] >= 2

    # Step 3: rebuild training samples (clear first; INSERT OR IGNORE keeps
    # old rows otherwise).
    from sqlalchemy import create_engine
    from funding_sim_lab.storage.schema import TrainingSampleRow
    from sqlalchemy.orm import Session

    engine = create_engine(db_url, future=True)
    with Session(engine) as s:
        s.query(TrainingSampleRow).delete()
        s.commit()

    build_training_samples(
        db_url=db_url, lookahead_cycles=1,
        alignment_tolerance_seconds=3600,
    )
    after = fetch_training_samples(db_url=db_url, limit=100)
    after_has_oi = sum(1 for s in after if s.get("has_open_interest_both"))
    assert after_has_oi > 0, "expected OI to be populated on both sides"

    # oi_change_1h features should be populated for at least one sample
    # (ts=08:00 looking back 1h/8h has OI series available).
    any_1h = [s for s in after if s.get("oi_change_1h_long") is not None
              and s.get("oi_change_1h_short") is not None]
    assert any_1h, "expected at least one sample with 1h OI-change for both sides"
    s0 = any_1h[0]
    assert s0["oi_change_diff_1h"] is not None

    # Derived open_interest_diff / ratio should also be populated now.
    any_oi_diff = [s for s in after if s.get("open_interest_diff") is not None]
    assert any_oi_diff
