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

