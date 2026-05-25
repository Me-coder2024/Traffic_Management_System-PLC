"""
state_store.py — In-memory lane state
Holds wait times, last-released timestamps, and current counts for all 4 lanes.
"""

import time

LANES = ['L1', 'L2', 'L3', 'L4']

class StateStore:
