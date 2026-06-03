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
