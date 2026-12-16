"""Shared test helpers for streaming-admission fixtures.

This module intentionally exposes no production API beyond the documented
streaming-budget environment variable.
"""

from panseg.core.streaming import BUDGET_ENV_VAR


def low_budget_override(monkeypatch, budget_bytes: int) -> int:
    """Override the streaming host-memory budget for one test via the env var.

    Returns the integer budget value set. ``monkeypatch`` restores the
    environment after the test.
    """
    value = int(budget_bytes)
    if value < 0:
        raise ValueError("budget_bytes must be non-negative")
    monkeypatch.setenv(BUDGET_ENV_VAR, str(value))
    return value
