"""
test_fairness.py
Tests for the fairness_balancer starvation prevention logic.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from traffic_controller.fairness_balancer import apply_starvation_guard, MAX_WAIT, STARVATION_BOOST


def test_no_boost_below_max_wait():
    """Lanes waiting less than MAX_WAIT should not receive a boost."""
    priorities = {'L1': 10.0, 'L2': 20.0, 'L3': 5.0, 'L4': 15.0}
    wait_times = {'L1': 0, 'L2': 89, 'L3': 45, 'L4': 30}
    result = apply_starvation_guard(priorities, wait_times)
    for lane in priorities:
        assert result[lane] == priorities[lane], (
            f"{lane} should not be boosted (wait={wait_times[lane]}s)"
        )


def test_boost_at_max_wait():
    """Lane at exactly MAX_WAIT should receive STARVATION_BOOST."""
    priorities = {'L1': 10.0, 'L2': 5.0, 'L3': 5.0, 'L4': 5.0}
    wait_times = {'L1': MAX_WAIT, 'L2': 0, 'L3': 0, 'L4': 0}
    result = apply_starvation_guard(priorities, wait_times)
    assert result['L1'] == priorities['L1'] + STARVATION_BOOST
    assert result['L2'] == priorities['L2']


def test_boost_above_max_wait():
    """Lane waiting more than MAX_WAIT should also receive STARVATION_BOOST."""
    priorities = {'L1': 0.0, 'L2': 0.0, 'L3': 0.0, 'L4': 0.0}
    wait_times = {'L1': 0, 'L2': 0, 'L3': 200, 'L4': 0}
    result = apply_starvation_guard(priorities, wait_times)
    assert result['L3'] == STARVATION_BOOST


def test_multiple_starved_lanes():
    """Multiple starved lanes all get the boost."""
    priorities = {'L1': 1.0, 'L2': 1.0, 'L3': 1.0, 'L4': 1.0}
    wait_times = {'L1': 90, 'L2': 120, 'L3': 10, 'L4': 95}
    result = apply_starvation_guard(priorities, wait_times)
    assert result['L1'] == 1.0 + STARVATION_BOOST
    assert result['L2'] == 1.0 + STARVATION_BOOST
    assert result['L3'] == 1.0   # not starved
    assert result['L4'] == 1.0 + STARVATION_BOOST


def test_original_dict_not_mutated():
    """apply_starvation_guard must not mutate the input priorities dict."""
    priorities = {'L1': 5.0, 'L2': 5.0, 'L3': 5.0, 'L4': 5.0}
    wait_times = {'L1': 100, 'L2': 0, 'L3': 0, 'L4': 0}
    original = dict(priorities)
    apply_starvation_guard(priorities, wait_times)
    assert priorities == original, "Input priorities dict was mutated"
