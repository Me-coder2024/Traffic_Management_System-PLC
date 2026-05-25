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
        with self._lock:
            priorities   = self._compute_priorities()
            release_lane = max(priorities, key=priorities.get)
            green_secs   = calculate_green_time(release_lane, self.store.lane_counts)

            # Pre-compute green times for all lanes for the UI
            all_green = {
                lane: calculate_green_time(lane, self.store.lane_counts)
                for lane in LANES
            }

            decision = {
                'release_lane':    release_lane,
                'green_seconds':   green_secs,
                'all_priorities':  {l: int(round(v)) for l, v in priorities.items()},
                'all_green_times': all_green,
                'lane_counts':     dict(self.store.lane_counts),
                'wait_times':      dict(self.store.wait_time),
                'timestamp':       int(time.time()),
            }
            self._last_decision = decision

            # Auto-commit: update state so next call reflects the release
            self.store.record_release(release_lane, green_secs)

            return decision

    def get_last_decision(self) -> dict:
        with self._lock:
            return dict(self._last_decision)

    def reset(self):
        with self._lock:
            self.store.reset()
            self._last_decision = {}

    # ── Internal ──────────────────────────────────────────────────────

    def _compute_priorities(self) -> dict:
        """
        Step 1: Weighted priority score
        Step 2: Starvation guard
        """
        now = time.time()
        priorities = {}

        for lane in LANES:
            count   = self.store.lane_counts[lane]
            wait    = self.store.wait_time[lane]
            # Recency penalty: seconds since last release (higher = less recent = lower penalty)
            # We invert: penalty is large when lane was JUST released (small elapsed time)
            elapsed_since_release = now - self.store.last_released[lane]
            # Recency penalty decreases as time passes — lanes released long ago get less penalty
            recency_penalty = max(0.0, 120.0 - elapsed_since_release)

            score = (count * W_COUNT) + (wait * W_WAIT) - (recency_penalty * W_RECENCY)
            priorities[lane] = score

        # Step 2: starvation guard
        priorities = apply_starvation_guard(priorities, self.store.wait_time)
        return priorities
