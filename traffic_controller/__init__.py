# Traffic Controller Module
from .lane_manager import LaneManager

# Module-level singleton — survives Flask dev-server reload
_lane_manager = None

def get_lane_manager():
    global _lane_manager
    if _lane_manager is None:
        _lane_manager = LaneManager()
    return _lane_manager
