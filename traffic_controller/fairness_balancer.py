"""
fairness_balancer.py — Starvation prevention
Applies a large priority boost to any lane that has been waiting too long.
"""

MAX_WAIT     = 90    # seconds before starvation guard triggers
STARVATION_BOOST = 1000  # priority boost to force release

