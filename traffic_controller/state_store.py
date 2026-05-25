"""
state_store.py — In-memory lane state
Holds wait times, last-released timestamps, and current counts for all 4 lanes.
"""

import time

LANES = ['L1', 'L2', 'L3', 'L4']

class StateStore:
    def __init__(self):
        self.reset()

    def reset(self):
        self.lane_counts   = {lane: 0 for lane in LANES}
        self.wait_time     = {lane: 0 for lane in LANES}   # seconds each lane has been waiting
        self.last_released = {lane: 0.0 for lane in LANES} # epoch time of last green
        self.release_history = []  # list of released lane ids (for cycle tracking)

    def update_counts(self, counts: dict):
        """Accept partial or full count dict and update stored counts."""
        for lane in LANES:
            if lane in counts:
                self.lane_counts[lane] = max(0, int(counts[lane]))

    def record_release(self, lane: str, green_seconds: int):
        """Called after a release decision — update wait times and timestamps."""
        for l in LANES:
            if l == lane:
                self.wait_time[l] = 0
                self.last_released[l] = time.time()
            else:
                self.wait_time[l] += green_seconds
        self.release_history.append(lane)
        # Keep history bounded
        if len(self.release_history) > 100:
            self.release_history = self.release_history[-100:]

    def get_snapshot(self) -> dict:
        return {
            'lane_counts':    dict(self.lane_counts),
            'wait_time':      dict(self.wait_time),
            'last_released':  dict(self.last_released),
        }
