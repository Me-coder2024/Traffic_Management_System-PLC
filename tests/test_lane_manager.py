"""
test_lane_manager.py
Unit tests for the LaneManager decision engine.
Run with: pytest tests/
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import pytest
from traffic_controller.lane_manager import LaneManager


# ── Test 1: Dense lane gets priority ─────────────────────────────────────────

def test_dense_lane_gets_priority():
    """Lane with most vehicles should be released first (all else equal)."""
    lm = LaneManager()
    lm.update({'L1': 2, 'L2': 50, 'L3': 3, 'L4': 4})
    decision = lm.decide()
    assert decision['release_lane'] == 'L2', (
        f"Expected L2 (50 vehicles) to be released, got {decision['release_lane']}"
    )


# ── Test 2: Starvation guard triggers at 90s ─────────────────────────────────

def test_starvation_guard_triggers():
    """A lane waiting >= 90s must get the +1000 boost and be released."""
    lm = LaneManager()
    # Give L1 a huge count so it would normally win
    lm.update({'L1': 100, 'L2': 1, 'L3': 1, 'L4': 1})

    # Manually set L3's wait time to 90s to trigger starvation guard
    lm.store.wait_time['L3'] = 90

    decision = lm.decide()
    assert decision['release_lane'] == 'L3', (
        f"Starvation guard should force L3 release, got {decision['release_lane']}"
    )


# ── Test 3: All 4 lanes cycle within 4 decisions ─────────────────────────────

def test_all_lanes_cycle_in_four_decisions():
    """Every lane must be released at least once in 4 consecutive decisions."""
    lm = LaneManager()
    lm.update({'L1': 10, 'L2': 10, 'L3': 10, 'L4': 10})

    released = set()
    for _ in range(4):
        d = lm.decide()
        released.add(d['release_lane'])

    assert released == {'L1', 'L2', 'L3', 'L4'}, (
        f"Not all lanes cycled. Released: {released}"
    )


