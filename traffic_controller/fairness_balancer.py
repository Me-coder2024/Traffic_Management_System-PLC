"""
fairness_balancer.py — Starvation prevention
Applies a large priority boost to any lane that has been waiting too long.
"""

MAX_WAIT     = 90    # seconds before starvation guard triggers
STARVATION_BOOST = 1000  # priority boost to force release

def apply_starvation_guard(priorities: dict, wait_times: dict) -> dict:
    """
    Mutates and returns the priorities dict.
    Any lane waiting >= MAX_WAIT gets STARVATION_BOOST added.
    """
    boosted = dict(priorities)
    for lane, wait in wait_times.items():
        if wait >= MAX_WAIT:
            boosted[lane] += STARVATION_BOOST
    return boosted
