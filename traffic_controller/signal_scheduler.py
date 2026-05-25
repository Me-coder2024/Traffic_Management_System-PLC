"""
signal_scheduler.py — Green time allocator
Calculates proportional green time for a lane based on its vehicle count
relative to the total across all lanes.
"""

MIN_GREEN = 10   # seconds
MAX_GREEN = 60   # seconds

