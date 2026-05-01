"""Regression tests for ingestion / storage / pipelines import hygiene.

These guard against the cycle between
``funding_sim_lab.ingestion.service`` and
``funding_sim_lab.storage.repository`` (which imports
``funding_sim_lab.ingestion.types``).  Importing the lightweight
``types`` module — or any of its consumers — must not partially
initialise ``repository`` via ``ingestion.__init__``.

Each test runs in a fresh subprocess so the import order is realistic
(no other test fixtures may have pre-populated ``sys.modules``).
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"


def _run(snippet: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{SRC_DIR}{os.pathsep}{existing}" if existing else str(SRC_DIR)
    )
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(snippet)],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
        check=False,
    )


def test_ingestion_types_import_without_service_cycle() -> None:
    result = _run(
        """
        import sys
        from funding_sim_lab.ingestion.types import (
            InstrumentInfo,
            RawFundingEvent,
        )
        assert InstrumentInfo is not None
        assert RawFundingEvent is not None
        # The lightweight types module must not have dragged in service /
        # repository as a side effect of ingestion/__init__.py.
        assert "funding_sim_lab.ingestion.service" not in sys.modules, (
            "ingestion.types must not transitively import ingestion.service"
        )
        """
    )
    assert result.returncode == 0, (
        f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
    )


def test_storage_repository_import_without_cycle() -> None:
    result = _run(
        """
        import importlib
        repo = importlib.import_module("funding_sim_lab.storage.repository")
        assert hasattr(repo, "apply_open_interest_to_snapshots"), (
            "repository must fully initialise (cycle would leave it partial)"
        )
        """
    )
    assert result.returncode == 0, (
        f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
    )


def test_rollout_import_without_cycle() -> None:
    result = _run(
        """
        from funding_sim_lab.pipelines.rollout import run_demo_rollout
        assert callable(run_demo_rollout)
        """
    )
    assert result.returncode == 0, (
        f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
    )
