"""
signal_scheduler.py — Green time allocator
Calculates proportional green time for a lane based on its vehicle count
relative to the total across all lanes.
"""

MIN_GREEN = 10   # seconds
MAX_GREEN = 60   # seconds

def calculate_green_time(lane: str, lane_counts: dict) -> int:
    """
    Proportional green time:
        green_time = clamp(MAX_GREEN * count / total, MIN_GREEN, MAX_GREEN)
    Returns an integer number of seconds.
    """
    total = sum(lane_counts.values())
    if total == 0:
        return MIN_GREEN

    ratio = lane_counts.get(lane, 0) / total
    raw = MAX_GREEN * ratio
    clamped = max(MIN_GREEN, min(MAX_GREEN, raw))
    return int(round(clamped))
