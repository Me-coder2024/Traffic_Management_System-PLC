"""
===========================================================================
  ADAPTIVE TRAFFIC SIGNAL CONTROLLER  -  v9.0 (Severe Traffic Optimised)
  Saturation Flow + Starvation Guard + Momentum-Directed AI Learning
===========================================================================

1. START-UP LOST TIME   - 3s reaction penalty before platoon moves.
2. ZERO-DEMAND PHASE SKIPPING - instantly skip empty lanes.
3. STAGED DISCHARGE     - queue discharge ramps with green time:
                          0-3s: 0v/s, 4-6s: 1v/s, 7-10s: 2v/s,
                          11+s: 2-3v/s by queue severity.
4. ADAPTIVE MAX-GREEN   - green ceiling rises with network severity:
                          Normal-25s, Severe-40s, Critical-60s.
5. STARVATION GUARD     - any lane waiting >=90s is force-elevated to
                          front of queue to prevent indefinite starvation.
6. MOMENTUM AI LEARNING - weight mutations are directional and build
                          momentum, converging faster under sustained jams.

==========================================================================="""

import csv
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
from typing import Dict, List, Optional, Tuple

# MQTT Integration
try:
    import mqtt_publisher
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False
    print("[WARNING] mqtt_publisher module not available. MQTT features disabled.")


# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

NUM_LANES = 4

# Timing Bounds
MIN_GREEN            = 8    # Absolute minimum green time before Gap-Out is allowed
MAX_GREEN_NORMAL     = 25   # Standard network cap
MAX_GREEN_SEVERE     = 40   # Any lane >= SEVERE_THRESHOLD
MAX_GREEN_CRITICAL   = 60   # Any lane >= CRITICAL_THRESHOLD
STARTUP_DELAY        = 3    # Seconds for platoon to start moving
YELLOW_TIME          = 3    # Intergreen yellow interval
ALL_RED_TIME         = 1    # Clearance interval before next green
GREEN_EXTENSION_TIME = 5    # Extra green granted per extension
MAX_GREEN_EXTENSIONS = 2    # Maximum extensions per served phase

# Severity thresholds (vehicles in a single lane)
SEVERE_THRESHOLD     = 25   # Heavy congestion mode
CRITICAL_THRESHOLD   = 45   # Emergency / max-priority mode

# Starvation guard: force-serve any lane waiting this long
STARVATION_LIMIT     = 90   # seconds

# Discharge rates (vehicles/second)
CLEAR_RATE_LIGHT     = 1    # Slow roll / low discharge
CLEAR_RATE_HEAVY     = 2    # Accelerated discharge
CLEAR_RATE_CRITICAL  = 3    # Saturation flow under critical demand

# Stochastic arrival bounds  (vehicles/second)
MIN_ARRIVAL          = 0.04
MAX_ARRIVAL          = 0.35  # Raised from 0.22 to model severe rush-hour

VALID_SIGNALS        = {"RED", "YELLOW", "GREEN", "ACCEL"}
CSV_LOG_FILE         = "traffic_log.csv"

# API Integration
API_BASE_URL         = "http://localhost:5000"
API_POLL_INTERVAL    = 2    # seconds between API polls
STRESS_TEST_CASES    = [
    (80, 50, 20, 10),
    (60, 58, 55, 50),
    (100, 10, 10, 10),
    (40, 40, 40, 40),
    (80, 80, 5, 5),
    (100, 100, 100, 100),
    (0, 0, 0, 0),
    (150, 120, 80, 40),
]
DEFAULT_STRESS_TEST_SECONDS = 180
LONG_RUN_SECONDS            = 1000
PHASE_STALL_LIMIT           = (
    MAX_GREEN_CRITICAL
    + (GREEN_EXTENSION_TIME * MAX_GREEN_EXTENSIONS)
    + YELLOW_TIME
    + ALL_RED_TIME
)


# ---------------------------------------------------------------------------
# STATE MANAGEMENT (INTEGER MATH)
# ---------------------------------------------------------------------------

class LaneState:
    """Runtime state for a single traffic lane."""
    def __init__(self, lane_id: int, vehicles: float):
        self.lane_id          : int   = lane_id
        self.vehicles         : int   = int(vehicles)
        self.previous_vehicles: int   = int(vehicles)
        self.growth_rate      : int   = 0
        self.cooldown         : int   = 0
        self.partial_arrivals : float = 0.0
        self.waiting_time     : int   = 0
        self.signal           : str   = "RED"
        self.arrival_rate     : float = _init_arrival(float(vehicles))
        self.total_cleared    : int   = 0   # cumulative throughput per lane

    def __repr__(self):
        return (f"Lane {self.lane_id} {self.signal:<5} "
                f"veh={self.vehicles} wait={self.waiting_time}s")


def _init_arrival(vehicles: float) -> float:
    # Heavier initial queues correlate with higher arrival rates (rush-hour)
    base = 0.06 + min(vehicles, 40.0) * 0.007
    return float(max(MIN_ARRIVAL, min(MAX_ARRIVAL, base + random.uniform(-0.02, 0.02))))


# ---------------------------------------------------------------------------
# API CLIENT — Fetch real vehicle counts from Flask YOLO detection
# ---------------------------------------------------------------------------

def _fetch_lane_counts_from_api() -> Optional[List[int]]:
    """
    Fetch live vehicle counts from the Flask web app's YOLO detection API.
    Returns [count_L1, count_L2, count_L3, count_L4] or None on failure.
    """
    if not REQUESTS_AVAILABLE:
        return None
    try:
        resp = requests.get(f"{API_BASE_URL}/api/lane/all_counts", timeout=3)
        if resp.status_code != 200:
            return None
        data = resp.json()
        counts = []
        for lane_id in ['L1', 'L2', 'L3', 'L4']:
            lane_data = data.get(lane_id, {})
            counts.append(int(lane_data.get('vehicle_count', 0)))
        return counts
    except Exception:
        return None


def _check_api_available() -> bool:
    """Check if the Flask web app API is reachable."""
    if not REQUESTS_AVAILABLE:
        print("[ERROR] 'requests' module not installed. Run: pip install requests")
        return False
    try:
        resp = requests.get(f"{API_BASE_URL}/api/lane/all_counts", timeout=5)
        return resp.status_code == 200
    except Exception as e:
        print(f"[ERROR] Cannot reach Flask API at {API_BASE_URL}: {e}")
        print("        Make sure app.py is running first (python app.py)")
        return False


def _fetch_api_lane_statuses() -> Optional[dict]:
    """Fetch full lane status info (status, mode, count) from the API."""
    if not REQUESTS_AVAILABLE:
        return None
    try:
        resp = requests.get(f"{API_BASE_URL}/api/lane/all_counts", timeout=3)
        if resp.status_code == 200:
            return resp.json()
        return None
    except Exception:
        return None


def _get_dynamic_clear_rate(vehicles: int, green_time: int) -> int:
    """Human-centered queue discharge rate based on elapsed green time."""
    if green_time <= STARTUP_DELAY:
        return 0
    if green_time <= 6:
        return CLEAR_RATE_LIGHT
    if green_time <= 10:
        return CLEAR_RATE_HEAVY
    if vehicles >= CRITICAL_THRESHOLD:
        return CLEAR_RATE_CRITICAL
    return CLEAR_RATE_HEAVY


def _estimate_clearance_time(vehicles_to_clear: int, initial_queue: int) -> int:
    """Estimate green seconds needed under staged queue discharge behavior."""
