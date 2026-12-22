# SPDX-License-Identifier: MIT-0
"""Twenty seeds of three simulated days with trouble, the checker on after every call.

The seeds run in a few worker processes, or the files would not fit their minute.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pytest

from studioforge.broker import simulator as s

SEEDS = range(20)
DAYS = 3.0


def run_seed(seed: int) -> dict[str, Any]:
    """One seed in one process: plain data back, or the checker's words."""
    try:
        sim = s.random_traffic(seed, DAYS)
    except AssertionError as error:
        return {"seed": seed, "failed": str(error)}
    checker = sim.checker
    assert checker is not None
    return {
        "seed": seed,
        "failed": None,
        "hours": sim.t / 3600.0,
        "counts": checker.counts,
        "restarts": sim.restarts,
        "longest_clean_wait_s": checker.longest_clean_wait,
    }


@pytest.fixture(scope="module")
def runs() -> list[dict[str, Any]]:
    workers = max(1, min(8, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_seed, SEEDS))


@pytest.mark.parametrize("seed", SEEDS)
def test_the_invariants_hold_for_three_days_of_random_traffic(runs, seed):
    """No double holder, no grant on a bad card, no partial grant, nobody forced by an equal or
    worse class, no guard or grace cut short, queue order, commit reserve, a reason for every
    wait, and no class 3 request waiting beyond its bound."""
    run = runs[seed]
    assert run["failed"] is None, run["failed"]
    assert run["hours"] >= 24 * DAYS and run["counts"]["grants"] > 50


def test_the_random_runs_reach_the_paths_they_are_meant_to_check(runs):
    """A storm that never cuts, drains or restarts anybody would pass for the wrong reason."""
    total: dict[str, int] = {}
    for run in runs:
        for name, count in run["counts"].items():
            total[name] = total.get(name, 0) + count
    assert total["grants"] > 2000 and total["notices"] > 300, total
    assert total["cuts"] > 20 and total["drained"] > 0, total
    assert sum(run["restarts"] for run in runs) > 10


def test_the_same_seed_gives_the_same_run():
    """Everything is deterministic from the seed."""
    first, second = (s.random_traffic(3, 1.0) for _ in range(2))
    assert first.metrics.to_dict() == second.metrics.to_dict()
    assert list(first.log) == list(second.log)


def test_a_different_seed_gives_a_different_run():
    assert (
        s.random_traffic(1, 0.25).metrics.to_dict() != s.random_traffic(2, 0.25).metrics.to_dict()
    )
