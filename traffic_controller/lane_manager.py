"""
lane_manager.py — Core decision engine
Implements the weighted priority algorithm with starvation guard.

Algorithm:
  priority[i] = count[i]*0.5 + wait_time[i]*0.35 - recency_penalty[i]*0.15
  Starvation guard: wait >= 90s → priority += 1000
  Green time: clamp(MAX_GREEN * count[i] / total, 10, 60)
  Release: argmax(priority)
"""

import time
import threading

from .state_store import StateStore, LANES
from .signal_scheduler import calculate_green_time
from .fairness_balancer import apply_starvation_guard

# Priority weights
W_COUNT   = 0.5
W_WAIT    = 0.35
W_RECENCY = 0.15


class LaneManager:
    def __init__(self):
        self.store = StateStore()
        self._lock = threading.Lock()
        self._last_decision: dict = {}

    # ── Public API ────────────────────────────────────────────────────

    def update(self, counts: dict):
        """Push fresh vehicle counts from the YOLO detector."""
        with self._lock:
            self.store.update_counts(counts)

    def decide(self) -> dict:
        """
        Compute and return the next release decision.
        Does NOT auto-advance state — call confirm_release() to commit.
        Returns:
            {
              release_lane: str,
              green_seconds: int,
              all_priorities: {L1..L4: int},
              all_green_times: {L1..L4: int},
              timestamp: int
            }
        """
