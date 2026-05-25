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


