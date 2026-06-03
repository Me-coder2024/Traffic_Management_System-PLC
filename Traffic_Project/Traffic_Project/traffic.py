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
    if vehicles_to_clear <= 0 or initial_queue <= 0:
        return 0

    remaining = vehicles_to_clear
    queue = initial_queue
    green_time = 0

    while remaining > 0 and queue > 0:
        green_time += 1
        rate = _get_dynamic_clear_rate(queue, green_time)
        if rate <= 0:
            continue

        cleared = min(rate, remaining, queue)
        remaining -= cleared
        queue -= cleared

    return green_time


def _get_max_green(lanes: 'List[LaneState]') -> int:
    """Dynamic green ceiling: rises when the network is severely congested."""
    worst = max(l.vehicles for l in lanes)
    if worst >= CRITICAL_THRESHOLD:
        return MAX_GREEN_CRITICAL
    if worst >= SEVERE_THRESHOLD:
        return MAX_GREEN_SEVERE
    return MAX_GREEN_NORMAL


def _severity_tier(lanes: 'List[LaneState]') -> str:
    worst = max(l.vehicles for l in lanes)
    if worst >= CRITICAL_THRESHOLD: return "CRITICAL"
    if worst >= SEVERE_THRESHOLD:   return "SEVERE"
    if worst >= 10:                 return "HEAVY"
    return "NORMAL"


def _severity_score(vehicles: int) -> int:
    if vehicles < 5:
        return 0
    if vehicles < 10:
        return 1
    if vehicles < SEVERE_THRESHOLD:
        return 2
    if vehicles < CRITICAL_THRESHOLD:
        return 3
    return 4


def _pressure_score(lane: LaneState) -> float:
    return (
        (lane.vehicles * 0.60)
        + (lane.waiting_time * 0.30)
        + (lane.growth_rate * 0.10)
    )


def _phase_cooldown_step(lanes: List[LaneState], served_lane_id: int = 0) -> None:
    for lane in lanes:
        lane.cooldown = max(0, lane.cooldown - 1)

    if served_lane_id > 0:
        served_lane = next((lane for lane in lanes if lane.lane_id == served_lane_id), None)
        if served_lane is not None:
            served_lane.cooldown = 1


def _network_health(lanes: List[LaneState]) -> float:
    average_wait_time = sum(l.waiting_time for l in lanes) / len(lanes) if lanes else 0.0
    total_queue = sum(l.vehicles for l in lanes)
    health = 100 - ((average_wait_time * 0.5) + (total_queue * 0.2))
    return max(0.0, min(100.0, health))


def _set_signal_states(
    lanes: List[LaneState], active_lane_id: int, phase_mode: str,
    countdown: int, time_elapsed: int
) -> None:
    for lane in lanes:
        lane.signal = "RED"

    if phase_mode == "GREEN":
        active_lane = next((lane for lane in lanes if lane.lane_id == active_lane_id), None)
        if active_lane is not None:
            active_lane.signal = "ACCEL" if (time_elapsed <= STARTUP_DELAY and countdown > 0) else "GREEN"
    elif phase_mode == "YELLOW":
        active_lane = next((lane for lane in lanes if lane.lane_id == active_lane_id), None)
        if active_lane is not None:
            active_lane.signal = "YELLOW"


def _plc_outputs(lanes: List[LaneState]) -> List[str]:
    outputs = []
    for lane in lanes:
        red = 1 if lane.signal == "RED" else 0
        yellow = 1 if lane.signal == "YELLOW" else 0
        green = 1 if lane.signal in {"GREEN", "ACCEL"} else 0
        outputs.append(
            f"L{lane.lane_id}_R={red} L{lane.lane_id}_Y={yellow} L{lane.lane_id}_G={green}"
        )
    return outputs


def _plc_outputs_as_json(lanes: List[LaneState]) -> Dict[str, int]:
    """Convert PLC outputs to JSON dictionary format for MQTT publishing."""
    output_dict = {}
    for lane in lanes:
        red = 1 if lane.signal == "RED" else 0
        yellow = 1 if lane.signal == "YELLOW" else 0
        green = 1 if lane.signal in {"GREEN", "ACCEL"} else 0
        output_dict[f"L{lane.lane_id}_R"] = red
        output_dict[f"L{lane.lane_id}_Y"] = yellow
        output_dict[f"L{lane.lane_id}_G"] = green
    return output_dict


def _mqtt_payload_from_state(
    lanes: List[LaneState],
    green_id: int,
    state: 'ControllerState',
) -> Dict[str, object]:
    """Build enriched MQTT payload from current controller state."""
    payload = _plc_outputs_as_json(lanes)
    payload["active_lane"] = int(green_id) if green_id else 0
    payload["next_selected_lane"] = int(state.next_selected_lane) if state.next_selected_lane else 0
    payload["priority_scores"] = {
        f"Lane{lane.lane_id}": round(_pressure_score(lane), 2)
        for lane in lanes
    }
    payload["priority_order"] = (
        state.current_ranking if state.current_ranking else compute_custom_ranking(lanes)
    )
    return payload


def _should_extend_green(lanes: List[LaneState], green_id: int) -> bool:
    ranking = compute_custom_ranking(lanes)
    if not ranking or ranking[0] != green_id:
        return False

    green_lane = next(l for l in lanes if l.lane_id == green_id)
    return _severity_score(green_lane.vehicles) >= 3 and green_lane.vehicles > 0


def _run_transition_phase(
    lanes: List[LaneState], state: 'ControllerState', lane_id: int, cycle: int,
    gap_out_status: str, target_pct: float, gap_out_thresh: int, duration: int,
    phase_mode: str, max_green: int, config: 'RunConfig',
    validation: 'ValidationEngine', logger: Optional['CSVTrafficLogger'],
    elapsed_seconds: int
) -> int:
    for countdown in range(duration, 0, -1):
        _capture_snapshot(
            lanes, state, cycle, elapsed_seconds, lane_id, countdown, max_green, gap_out_status,
            target_pct, gap_out_thresh, elapsed_seconds, phase_mode, config,
            validation, logger
        )
        elapsed_seconds = _advance_simulation_second(elapsed_seconds, config)
        validation.validate_snapshot(lanes, state, lane_id, elapsed_seconds, 0, 0)
        if config.max_seconds is not None and elapsed_seconds >= config.max_seconds:
            break
    return elapsed_seconds


# ---------------------------------------------------------------------------
# REAL-TIME AI CLEARANCE TRAINER
# ---------------------------------------------------------------------------

class AIEngine:
    def __init__(self):
        self.epoch            = 1
        self.w_base           = 1.0   # Base clearance ratio (target lane)
        self.w_penalty        = 0.6   # Penalty for competing traffic
        self.bias             = 4.0   # Safety buffer (seconds)
        # Momentum terms - carry directional pressure across epochs
        self.m_base           = 0.0
        self.m_penalty        = 0.0
        self.m_bias           = 0.0
        self.momentum_decay   = 0.7
        self.consecutive_jams = 0     # How many epochs the queue has been growing
        self.previous_queue   = 9999.0
        self.trend            = "INITIALIZING..."

    def train_epoch(self, current_total_queue: int) -> None:
        self.epoch += 1
        delta_queue = current_total_queue - self.previous_queue

        if delta_queue <= 0:
            self.consecutive_jams = max(0, self.consecutive_jams - 1)
            self.trend = (
                f"OPTIMIZING  ([OK] Queue down {abs(int(delta_queue))}v "
                f"| Jam streak: {self.consecutive_jams})"
            )
            # Conservative nudge: stay near what is working
            nudge = random.uniform(-0.02, 0.02)
            self.m_penalty = self.momentum_decay * self.m_penalty + nudge
            self.w_penalty = max(0.1, min(0.9, self.w_penalty + self.m_penalty))
        else:
            self.consecutive_jams += 1
            severity = min(self.consecutive_jams, 10)
            self.trend = (
                f"EXPLORING   ([X] Queue grew +{int(delta_queue)}v "
                f"| Jam streak: {self.consecutive_jams})"
            )
            # Momentum-directed: push harder the longer jams persist
            db = random.uniform(-0.05, 0.20) * (1 + severity * 0.05)
            self.m_base    = self.momentum_decay * self.m_base    + db
            self.w_base    = max(0.5, min(1.0, self.w_base    + self.m_base))

            dp = random.uniform(-0.05, 0.20) * (1 + severity * 0.04)
            self.m_penalty = self.momentum_decay * self.m_penalty + dp
            self.w_penalty = max(0.1, min(0.9, self.w_penalty + self.m_penalty))

            dbi = random.uniform(-0.5, 1.5) * (1 + severity * 0.1)
            self.m_bias    = self.momentum_decay * self.m_bias   + dbi
            self.bias      = max(3.0, min(12.0, self.bias        + self.m_bias))

        self.previous_queue = current_total_queue

    def compute_clearance_plan(
        self, target_id: int, lanes: List[LaneState]
    ) -> Tuple[int, float, int]:
        target = next(l for l in lanes if l.lane_id == target_id)
        competing = sum(l.vehicles for l in lanes) - target.vehicles

        CAPACITY   = 100.0
        x_compete  = min(competing / CAPACITY, 1.0)

        # Severity bonus: force more aggressive clearance for critical lanes
        if target.vehicles >= CRITICAL_THRESHOLD:
            sev_bonus = 0.25
        elif target.vehicles >= SEVERE_THRESHOLD:
            sev_bonus = 0.12
        else:
            sev_bonus = 0.0

        clearance_ratio = max(
            0.15,
            min(1.0, self.w_base - (x_compete * self.w_penalty) + sev_bonus)
        )
        cars_to_clear          = int(target.vehicles * clearance_ratio)
        dynamic_gap_out_target = target.vehicles - cars_to_clear

        clear_seconds  = _estimate_clearance_time(cars_to_clear, target.vehicles)
        allocated_time = clear_seconds + int(self.bias)
        max_green      = _get_max_green(lanes)
        allocated_time = max(MIN_GREEN, min(max_green, allocated_time))

        return allocated_time, clearance_ratio, dynamic_gap_out_target


class ControllerState:
    def __init__(self):
        self.allocation_phase : int      = 0
        self.current_ranking  : List[int]= []
        self.next_selected_lane: int     = 0
        self.ai               = AIEngine()
        self.cycle_throughput : int      = 0  # vehicles cleared this cycle
        self.total_throughput : int      = 0  # all-time vehicles cleared


@dataclass
class RunConfig:
    max_cycles: Optional[int] = None
    max_seconds: Optional[int] = None
    realtime: bool = True
    show_display: bool = True
    log_to_csv: bool = True
    validation_output: bool = True
    mode_label: str = "NORMAL MODE"
    api_mode: bool = False


class CSVTrafficLogger:
    def __init__(self, file_path: str = CSV_LOG_FILE):
        self.file_path = file_path
        self._ensure_header()

    def _ensure_header(self) -> None:
        if os.path.exists(self.file_path):
            return

        with open(self.file_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "Timestamp",
                "Cycle",
                "Lane",
                "Vehicles",
                "WaitingTime",
                "GrowthRate",
                "Signal",
                "NetworkHealth",
                "Throughput",
            ])

    def append_rows(
        self,
        cycle: int,
        lanes: List[LaneState],
        network_health: float,
        throughput: float,
    ) -> None:
        timestamp = datetime.now().isoformat(timespec="seconds")
        with open(self.file_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            for lane in lanes:
                writer.writerow([
                    timestamp,
                    cycle,
                    lane.lane_id,
                    lane.vehicles,
                    lane.waiting_time,
                    lane.growth_rate,
                    lane.signal,
                    f"{network_health:.2f}",
                    f"{throughput:.2f}",
                ])


class ValidationEngine:
    def __init__(self, lanes: List[LaneState]):
        lane_ids = [lane.lane_id for lane in lanes]
        self.average_wait_time: float = 0.0
        self.max_wait_time: int = 0
        self.total_queue: int = 0
        self.vehicles_cleared: int = 0
        self.throughput: float = 0.0
        self.network_health: float = 0.0
        self.starvation_events: int = 0
        self.green_extensions: int = 0
        self.gap_out_events: int = 0
        self.green_extension_count: int = 0
        self.gap_out_count: int = 0
        self.last_served_second: Dict[int, int] = {lane_id: 0 for lane_id in lane_ids}
        self.starvation_active: Dict[int, bool] = {lane_id: False for lane_id in lane_ids}
        self.failure_reasons: List[str] = []
        self.last_total_throughput: int = 0
        self.last_progress_second: int = 0

    def update_metrics(self, lanes: List[LaneState], state: ControllerState, elapsed_seconds: int) -> None:
        self.average_wait_time = (
            sum(l.waiting_time for l in lanes) / len(lanes) if lanes else 0.0
        )
        self.max_wait_time = max((l.waiting_time for l in lanes), default=0)
        self.total_queue = sum(l.vehicles for l in lanes)
        self.vehicles_cleared = state.cycle_throughput
        self.throughput = (
            state.total_throughput / elapsed_seconds
            if elapsed_seconds > 0 else float(state.total_throughput)
        )
        self.network_health = _network_health(lanes)

        if state.total_throughput != self.last_total_throughput or self.total_queue == 0:
            self.last_progress_second = elapsed_seconds
            self.last_total_throughput = state.total_throughput

    def record_service(self, lane_id: int, elapsed_seconds: int) -> None:
        self.last_served_second[lane_id] = elapsed_seconds

    def record_starvation_event(self, lane_id: int) -> None:
        self.starvation_events += 1
        print("[STARVATION GUARD ACTIVATED]")
        print(f"Lane {lane_id}")

    def detect_starvation(self, lanes: List[LaneState]) -> None:
        for lane in lanes:
            is_starving = lane.waiting_time >= STARVATION_LIMIT
            if is_starving and not self.starvation_active[lane.lane_id]:
                self.starvation_active[lane.lane_id] = True
                self.record_starvation_event(lane.lane_id)
            elif not is_starving:
                self.starvation_active[lane.lane_id] = False

    def record_green_extension(self) -> None:
        self.green_extensions += 1
        self.green_extension_count += 1

    def record_gap_out(self) -> None:
        self.gap_out_events += 1
        self.gap_out_count += 1

    def _record_failure(self, reason: str) -> None:
        if reason not in self.failure_reasons:
            self.failure_reasons.append(reason)

    def validate_snapshot(
        self,
        lanes: List[LaneState],
        state: ControllerState,
        selected_lane_id: int,
        elapsed_seconds: int,
        phase_elapsed: int,
        extensions_used: int,
    ) -> bool:
        self.update_metrics(lanes, state, elapsed_seconds)

        if any(lane.vehicles < 0 for lane in lanes):
            self._record_failure("Negative vehicle count detected.")
        if any(lane.waiting_time < 0 for lane in lanes):
            self._record_failure("Negative waiting time detected.")
        if extensions_used > MAX_GREEN_EXTENSIONS:
            self._record_failure("Infinite green extension loop detected.")
        if phase_elapsed > PHASE_STALL_LIMIT:
            self._record_failure("Phase time exceeded safe bounds.")
        if any(lane.signal not in VALID_SIGNALS for lane in lanes):
            self._record_failure("Invalid signal state detected.")
        if state.cycle_throughput < 0 or state.total_throughput < 0 or state.total_throughput > 1_000_000_000:
            self._record_failure("Throughput overflow detected.")

        for lane in lanes:
            ignored_for = elapsed_seconds - self.last_served_second.get(lane.lane_id, 0)
            if lane.vehicles > 0 and lane.waiting_time >= STARVATION_LIMIT and ignored_for > (STARVATION_LIMIT + MAX_GREEN_CRITICAL):
                self._record_failure(f"Lane {lane.lane_id} appears permanently ignored.")

        if (
            self.total_queue > 0
            and elapsed_seconds - self.last_progress_second > PHASE_STALL_LIMIT
            and selected_lane_id == 0
        ):
            self._record_failure("Cooldown deadlock detected.")
        elif (
            self.total_queue > 0
            and elapsed_seconds - self.last_progress_second > PHASE_STALL_LIMIT
            and all(lane.cooldown > 0 for lane in lanes if lane.vehicles > 0)
        ):
            self._record_failure("Cooldown deadlock detected.")

        return not self.failure_reasons

    def print_validation_status(self) -> None:
        if self.failure_reasons:
            print("[VALIDATION FAILED]")
            print(f"Reason: {self.failure_reasons[-1]}")
        else:
            print("[VALIDATION PASS]")

    def latest_failure(self) -> Optional[str]:
        return self.failure_reasons[-1] if self.failure_reasons else None



# ---------------------------------------------------------------------------
# CUSTOM RANKING LOGIC
# ---------------------------------------------------------------------------

def compute_custom_ranking(lanes: List[LaneState]) -> List[int]:
    """
    STARVATION GUARD: any lane waiting >= STARVATION_LIMIT seconds is
    force-elevated to the front, ordered by longest wait first.
    Remaining slots follow descending adaptive priority score.
    """
    starving = sorted(
        [l for l in lanes if l.waiting_time >= STARVATION_LIMIT],
        key=lambda l: -l.waiting_time
    )
    non_starving = [l for l in lanes if l.waiting_time < STARVATION_LIMIT]
    return [l.lane_id for l in starving] + _standard_rank(non_starving)


def _standard_rank(pool: List[LaneState]) -> List[int]:
    """Sort non-starving lanes by descending adaptive priority score."""
    ranked = sorted(
        pool,
        key=lambda l: (
            -_pressure_score(l),
            -l.vehicles,
            -l.waiting_time,
            -l.growth_rate,
            l.lane_id,
        )
    )
    return [lane.lane_id for lane in ranked]


def _pick_eligible_lane(lanes: List[LaneState], ranking: List[int]) -> int:
    lane_map = {lane.lane_id: lane for lane in lanes}
    fallback_lane = 0
    fallback_non_empty_lane = 0

    for lane_id in ranking:
        lane = lane_map[lane_id]
        if fallback_lane == 0:
            fallback_lane = lane_id
        if lane.vehicles <= 0:
            continue
        if fallback_non_empty_lane == 0:
            fallback_non_empty_lane = lane_id

        cooldown_blocked = (
            lane.cooldown > 0
            and lane.waiting_time < STARVATION_LIMIT
            and lane.vehicles < CRITICAL_THRESHOLD
        )
        if not cooldown_blocked:
            return lane_id

    if fallback_non_empty_lane > 0:
        return fallback_non_empty_lane

    return fallback_lane if fallback_lane > 0 else 1


def _refresh_next_selection(lanes: List[LaneState], state: ControllerState) -> int:
    state.current_ranking = compute_custom_ranking(lanes)
    state.next_selected_lane = _pick_eligible_lane(lanes, state.current_ranking)
    return state.next_selected_lane


def select_allocated_lane(lanes: List[LaneState], state: ControllerState) -> int:
    if state.allocation_phase == 0 or not state.current_ranking:
        if state.ai.epoch > 1:
            state.ai.train_epoch(sum(l.vehicles for l in lanes))
        else:
            state.ai.previous_queue = sum(l.vehicles for l in lanes)
            state.ai.epoch += 1

    return _refresh_next_selection(lanes, state)


# ---------------------------------------------------------------------------
# TRAFFIC DYNAMICS (WITH ACCELERATION PHYSICS)
# ---------------------------------------------------------------------------

def update_traffic_per_second(
    lanes: List[LaneState], green_id: int, time_elapsed: int, state: ControllerState,
    api_mode: bool = False
) -> None:
    # In API mode, fetch fresh counts from the YOLO detection API periodically
    api_counts = None
    if api_mode:
        api_counts = _fetch_lane_counts_from_api()

    for lane in lanes:
        lane.arrival_rate = max(
            MIN_ARRIVAL,
            min(MAX_ARRIVAL, lane.arrival_rate + random.uniform(-0.015, 0.015))
        )

        if lane.lane_id == green_id:
            # STAGED DISCHARGE + STARTUP LOST TIME
            if lane.vehicles > 0:
                rate    = _get_dynamic_clear_rate(lane.vehicles, time_elapsed)
                cleared = min(rate, lane.vehicles)
                lane.vehicles          -= cleared
                lane.total_cleared     += cleared
                state.cycle_throughput += cleared
                state.total_throughput += cleared
            lane.waiting_time = 0
            lane.signal = "GREEN"
        else:
            if api_mode and api_counts is not None:
                # Use real YOLO-detected counts for RED lanes
                api_count = api_counts[lane.lane_id - 1]  # lane_id is 1-indexed
                if api_count > 0:
                    lane.vehicles = api_count
                # If API returns 0 but no feed is active, keep existing count
            else:
                # Simulation mode: accumulate fractional arrivals
                lane.partial_arrivals += lane.arrival_rate
                if lane.partial_arrivals >= 1.0:
                    new_cars = int(lane.partial_arrivals)
                    lane.vehicles += new_cars
                    lane.partial_arrivals -= new_cars
            lane.waiting_time += 1
            lane.signal = "RED"

        lane.growth_rate = lane.vehicles - lane.previous_vehicles
        lane.previous_vehicles = lane.vehicles


# ---------------------------------------------------------------------------
# DISPLAY
# ---------------------------------------------------------------------------

def _clear():
    if os.name == "nt":
        os.system("")
    sys.stdout.write("\033[2J\033[H")
    sys.stdout.flush()

def _congestion_label(v: float) -> str:
    if v < 5:                  return "Clear   "
    if v < 10:                 return "Low     "
    if v < SEVERE_THRESHOLD:   return "Moderate"
    if v < CRITICAL_THRESHOLD: return "Severe  "
    return "CRITICAL"

def _queue_bar(v: int, cap: int = 70, width: int = 18) -> str:
    filled = int(min(v / cap, 1.0) * width)
    ch = "\u2588" if v >= CRITICAL_THRESHOLD else ("#" if v >= SEVERE_THRESHOLD else "-")
    return "[" + ch * filled + "." * (width - filled) + "]"

def display_system(
    lanes: List[LaneState], state: ControllerState, green_id: int,
    countdown: int, max_green: int, cycle: int, gap_out_status: str,
    target_pct: float, gap_out_thresh: int, time_elapsed: int,
    phase_mode: str = "GREEN"
):
    _clear()
    W  = 88
    DL = "=" * W
    SL = "-" * W

    _set_signal_states(lanes, green_id, phase_mode, countdown, time_elapsed)

    tier = _severity_tier(lanes)
    tier_tag = {"NORMAL": "NORMAL ", "HEAVY": "HEAVY  ",
                "SEVERE": "SEVERE!", "CRITICAL": "!!!CRITICAL!!!"}.get(tier, tier)
    current_scores = {lane.lane_id: _pressure_score(lane) for lane in lanes}
    total_q  = sum(l.vehicles for l in lanes)
    denom    = state.total_throughput + total_q
    eff      = (state.total_throughput / denom * 100) if denom > 0 else 0.0
    health   = _network_health(lanes)
    gl       = next(l for l in lanes if l.lane_id == green_id)
    rate     = _get_dynamic_clear_rate(gl.vehicles, time_elapsed) if phase_mode == "GREEN" else 0

    print(DL)
    print(f"  ADAPTIVE TRAFFIC CONTROLLER v9.0 \u2014 Severe Traffic Optimised".center(W))
    print(DL)

    roles        = ["ADAPTIVE", "ADAPTIVE", "ADAPTIVE", "ADAPTIVE"]
    current_role = roles[state.allocation_phase] if state.allocation_phase < len(roles) else "OVERRIDE"
    mode         = "Peak (Partial Clear)" if target_pct < 0.60 else "Full Clear"

    print(
        f"  Cycle {cycle:<5d} Phase: {state.allocation_phase+1}/{NUM_LANES}"
        f" ({current_role:<14}) Active: Lane {green_id}  "
        f"Limit: {max_green:>3d}s  Network: [{tier_tag}]"
    )
    print(
        f"  AI GOAL: Clear {target_pct*100:3.0f}% [{mode:<20}] "
        f"Gap-out<=>{gap_out_thresh:<2d}v  Discharge: {rate}v/s  "
        f"Efficiency: {eff:5.1f}%"
    )

    if gap_out_status:
        print(SL)
        print(f"  >> ACTUATED EVENT: {gap_out_status}")

    print(DL)
    print(
        f"  {'LANE':<6}{'SIGNAL':<9}{'QUEUE (cap=70)':<22}{'VEH':>5}"
        f" {'WAIT':>7}  {'SEVERITY':<10}{'TIMER':>8}  {'CLEARED':>8}"
    )
    print(SL)

    for lane in lanes:
        is_phase_lane = (lane.lane_id == green_id and phase_mode != "ALL_RED")
        sig = lane.signal
        if sig == "RED" and lane.waiting_time >= STARVATION_LIMIT:
            sig = "STARVE!"

        bar   = _queue_bar(lane.vehicles)
        timer = f"{countdown:>2d}s ->" if is_phase_lane else ""
        mark  = "  << ACTIVE" if is_phase_lane else ""

        q_pos = ""
        if lane.lane_id in state.current_ranking:
            idx = state.current_ranking.index(lane.lane_id)
            if idx > 0:
                q_pos = f" (Q#{idx + 1})"

        print(
            f"  Lane {lane.lane_id:<2} {sig:<9}{bar:<22}"
            f"{lane.vehicles:>5d} {lane.waiting_time:>5d}s  "
            f"{_congestion_label(lane.vehicles):<10}"
            f"{timer:>8}  {lane.total_cleared:>7d}v{mark}{q_pos}"
        )

    print(DL)
    ai = state.ai
    print(
        f"  AI Epoch {ai.epoch:<5}  "
        f"BaseClear:{ai.w_base:.3f}  Penalty:{ai.w_penalty:.3f}  "
        f"Bias:{ai.bias:.2f}  JamStreak:{ai.consecutive_jams}"
    )
    print(f"  {ai.trend}")
    print(
        f"  Network: {total_q:>4d} queued  "
        f"| Cycle cleared: {state.cycle_throughput:>4d}v  "
        f"| All-time cleared: {state.total_throughput:>6d}v"
    )
    print(f"  NETWORK HEALTH: {health:5.1f}%")
    print(SL)
    print("  CURRENT PRIORITY SCORES")
    for lane_id in range(1, NUM_LANES + 1):
        print(f"  Lane {lane_id}: {current_scores.get(lane_id, 0.0):5.2f}")
    print(f"  NEXT SELECTED LANE: {state.next_selected_lane}")
    print(SL)
    print("  PLC OUTPUTS")
    for output in _plc_outputs(lanes):
        print(f"  {output}")
    print(DL)


def _compute_controller_score(
    validation: ValidationEngine,
    state: ControllerState,
    initial_total_queue: int,
) -> float:
    if initial_total_queue > 0:
        throughput_score = min(100.0, (state.total_throughput / initial_total_queue) * 100.0)
        queue_reduction_score = (
            (initial_total_queue - validation.total_queue) / initial_total_queue
        ) * 100.0
    else:
        throughput_score = 100.0 if state.total_throughput == 0 else 0.0
        queue_reduction_score = 100.0 if validation.total_queue == 0 else 0.0

    queue_reduction_score = max(0.0, min(100.0, queue_reduction_score))
    average_wait_score = max(
        0.0,
        min(100.0, 100.0 - ((validation.average_wait_time / max(1, STARVATION_LIMIT)) * 100.0))
    )
    health_score = max(0.0, min(100.0, validation.network_health))

    score = (
        (throughput_score * 0.40)
        + (average_wait_score * 0.30)
        + (queue_reduction_score * 0.20)
        + (health_score * 0.10)
    )
    return max(0.0, min(100.0, score))


def _print_performance_report(
    validation: ValidationEngine,
    state: ControllerState,
    initial_total_queue: int,
) -> float:
    queue_reduction = initial_total_queue - validation.total_queue
    score = _compute_controller_score(validation, state, initial_total_queue)

    print("PERFORMANCE REPORT")
    print(f"Average Wait: {validation.average_wait_time:.2f}s")
    print(f"Maximum Wait: {validation.max_wait_time}s")
    print(f"Current Queue: {validation.total_queue} vehicles")
    print(f"Vehicles Cleared: {validation.vehicles_cleared} vehicles")
    print(f"Throughput: {validation.throughput:.2f} veh/s")
    print(f"Network Health: {validation.network_health:.2f}%")
    print(f"Gap-Out Events: {validation.gap_out_events}")
    print(f"Green Extensions: {validation.green_extensions}")
    print(f"Starvation Events: {validation.starvation_events}")
    print(f"Queue Reduction: {queue_reduction} vehicles")
    print(f"GAP-OUT EVENTS: {validation.gap_out_count}")
    print(f"GREEN EXTENSION USED: {validation.green_extension_count} TIMES")
    print(f"CONTROLLER SCORE: {score:.0f}/100")
    validation.print_validation_status()
    return score


def _capture_snapshot(
    lanes: List[LaneState],
    state: ControllerState,
    cycle: int,
    elapsed_seconds: int,
    green_id: int,
    countdown: int,
    max_green: int,
    gap_out_status: str,
    target_pct: float,
    gap_out_thresh: int,
    time_elapsed: int,
    phase_mode: str,
    config: RunConfig,
    validation: ValidationEngine,
    logger: Optional[CSVTrafficLogger],
) -> None:
    if config.show_display:
        display_system(
            lanes, state, green_id, countdown, max_green, cycle, gap_out_status,
            target_pct, gap_out_thresh, time_elapsed, phase_mode
        )
    else:
        _set_signal_states(lanes, green_id, phase_mode, countdown, time_elapsed)

    # MQTT Publishing - Publish PLC signal states
    # This is independent of traffic control logic and failures are gracefully handled
    if MQTT_AVAILABLE:
        try:
            plc_data = _mqtt_payload_from_state(lanes, green_id, state)
            mqtt_publisher.publish_signal_state(plc_data)
        except Exception as e:
            print(f"[MQTT ERROR] {e}")
            # Continue operation - MQTT failure must never stop traffic control

    validation.update_metrics(lanes, state, elapsed_seconds)
    if logger is not None:
        logger.append_rows(cycle, lanes, validation.network_health, validation.throughput)


def _advance_simulation_second(elapsed_seconds: int, config: RunConfig) -> int:
    if config.realtime:
        time.sleep(1)
    return elapsed_seconds + 1


def _should_stop_run(cycle: int, elapsed_seconds: int, config: RunConfig) -> bool:
    if config.max_cycles is not None and cycle >= config.max_cycles:
        return True
    if config.max_seconds is not None and elapsed_seconds >= config.max_seconds:
        return True
    return False


def _build_result(
    validation: ValidationEngine,
    state: ControllerState,
    initial_total_queue: int,
    elapsed_seconds: int,
    stable: bool,
    mode_label: str,
) -> Dict[str, object]:
    queue_reduction = initial_total_queue - validation.total_queue
    score = _compute_controller_score(validation, state, initial_total_queue)
    return {
        "mode": mode_label,
        "elapsed_seconds": elapsed_seconds,
        "average_wait": validation.average_wait_time,
        "max_wait": validation.max_wait_time,
        "throughput": validation.throughput,
        "vehicles_cleared": state.total_throughput,
        "queue_reduction": queue_reduction,
        "network_health": validation.network_health,
        "starvation_events": validation.starvation_events,
        "green_extensions": validation.green_extensions,
        "gap_out_events": validation.gap_out_events,
        "validation_passed": not validation.failure_reasons,
        "validation_reason": validation.latest_failure(),
        "controller_score": score,
        "stable": stable and not validation.failure_reasons,
    }


# ---------------------------------------------------------------------------
# MAIN CONTROL LOOP
# ---------------------------------------------------------------------------

def run_controller(
    lanes: List[LaneState],
    config: Optional[RunConfig] = None,
) -> Dict[str, object]:
    config = config or RunConfig()
    state = ControllerState()
    cycle = 0
    elapsed_seconds = 0
    initial_total_queue = sum(l.vehicles for l in lanes)
    state.ai.previous_queue = initial_total_queue
    validation = ValidationEngine(lanes)
    logger = CSVTrafficLogger() if config.log_to_csv else None
    stable = True

    try:
        while True:
            if _should_stop_run(cycle, elapsed_seconds, config):
                break

            cycle += 1
            state.cycle_throughput = 0  # Reset per-cycle counter
            next_green_id = select_allocated_lane(lanes, state)
            validation.record_service(next_green_id, elapsed_seconds)
            ai_max_green, target_pct, gap_out_thresh = state.ai.compute_clearance_plan(next_green_id, lanes)
            phase_green_cap = _get_max_green(lanes)
            gap_out_status = ""
            green_lane_obj = next(l for l in lanes if l.lane_id == next_green_id)

            # ZERO-DEMAND PHASE SKIPPING
            if green_lane_obj.vehicles == 0:
                gap_out_status = f"Lane {next_green_id} Empty! Instant Phase Skip Triggered (Saved {ai_max_green}s)"
                _capture_snapshot(
                    lanes, state, cycle, elapsed_seconds, next_green_id, 0, ai_max_green,
                    gap_out_status, target_pct, gap_out_thresh, 0, "GREEN", config,
                    validation, logger
                )
                elapsed_seconds = _advance_simulation_second(elapsed_seconds, config)
                validation.validate_snapshot(lanes, state, next_green_id, elapsed_seconds, 0, 0)
                _phase_cooldown_step(lanes)
                _refresh_next_selection(lanes, state)
                elapsed_seconds = _run_transition_phase(
                    lanes, state, next_green_id, cycle, gap_out_status, target_pct,
                    gap_out_thresh, YELLOW_TIME, "YELLOW", ai_max_green, config,
                    validation, logger, elapsed_seconds
                )
                elapsed_seconds = _run_transition_phase(
                    lanes, state, next_green_id, cycle, gap_out_status, target_pct,
                    gap_out_thresh, ALL_RED_TIME, "ALL_RED", ai_max_green, config,
                    validation, logger, elapsed_seconds
                )
                state.allocation_phase += 1
                if state.allocation_phase >= NUM_LANES:
                    state.allocation_phase = 0

                validation.update_metrics(lanes, state, elapsed_seconds)
                _print_performance_report(validation, state, initial_total_queue)
                stable = stable and not validation.failure_reasons
                continue

            time_elapsed_this_phase = 0
            green_window = ai_max_green
            extensions_used = 0
            phase_completed = False
            gap_out_triggered = False
            stop_requested = False

            while not phase_completed:
                display_limit = ai_max_green if extensions_used == 0 else phase_green_cap

                for countdown in range(green_window, 0, -1):
                    # FIX #3: Display pre-update state FIRST so the countdown timer
                    # and vehicle counts shown are in sync. Update happens after the
                    # sleep, so gap-out decisions use the correct post-tick counts and
                    # the "Saved Xs" figure matches exactly what will be skipped.
                    _capture_snapshot(
                        lanes, state, cycle, elapsed_seconds, next_green_id, countdown,
                        display_limit, gap_out_status, target_pct, gap_out_thresh,
                        time_elapsed_this_phase, "GREEN", config, validation, logger
                    )
                    elapsed_seconds = _advance_simulation_second(elapsed_seconds, config)
                    time_elapsed_this_phase += 1
                    update_traffic_per_second(lanes, next_green_id, time_elapsed_this_phase, state,
                                              api_mode=getattr(config, 'api_mode', False))
                    validation.detect_starvation(lanes)
                    validation.validate_snapshot(
                        lanes, state, next_green_id, elapsed_seconds,
                        time_elapsed_this_phase, extensions_used
                    )

                    if _should_stop_run(cycle, elapsed_seconds, config):
                        stop_requested = True
                        phase_completed = True
                        break

                    # DYNAMIC GAP-OUT LIMIT
                    # After this tick, countdown-1 seconds would remain -> exact savings.
                    if time_elapsed_this_phase >= MIN_GREEN and green_lane_obj.vehicles <= gap_out_thresh:
                        gap_out_status = (
                            f"Lane {next_green_id} Hit Dynamic Target! "
                            f"Gap-Out triggered (Saved {countdown - 1}s)"
                        )
                        validation.record_gap_out()
                        _capture_snapshot(
                            lanes, state, cycle, elapsed_seconds, next_green_id,
                            countdown - 1, display_limit, gap_out_status, target_pct,
                            gap_out_thresh, time_elapsed_this_phase, "GREEN", config,
                            validation, logger
                        )
                        elapsed_seconds = _advance_simulation_second(elapsed_seconds, config)
                        validation.validate_snapshot(
                            lanes, state, next_green_id, elapsed_seconds,
                            time_elapsed_this_phase, extensions_used
                        )
                        gap_out_triggered = True
                        phase_completed = True
                        break

                if gap_out_triggered or stop_requested:
                    break

                remaining_green_cap = phase_green_cap - time_elapsed_this_phase
                if extensions_used >= MAX_GREEN_EXTENSIONS:
                    phase_completed = True
                elif remaining_green_cap < GREEN_EXTENSION_TIME:
                    phase_completed = True
                elif _should_extend_green(lanes, next_green_id):
                    green_window = GREEN_EXTENSION_TIME
                    gap_out_status = "GREEN EXTENSION ACTIVATED (+5s)"
                    extensions_used += 1
                    validation.record_green_extension()
                else:
                    phase_completed = True

            _phase_cooldown_step(lanes, next_green_id)
            _refresh_next_selection(lanes, state)
            elapsed_seconds = _run_transition_phase(
                lanes, state, next_green_id, cycle, gap_out_status, target_pct,
                gap_out_thresh, YELLOW_TIME, "YELLOW", ai_max_green, config,
                validation, logger, elapsed_seconds
            )
            elapsed_seconds = _run_transition_phase(
                lanes, state, next_green_id, cycle, gap_out_status, target_pct,
                gap_out_thresh, ALL_RED_TIME, "ALL_RED", ai_max_green, config,
                validation, logger, elapsed_seconds
            )

            state.allocation_phase += 1
            if state.allocation_phase >= NUM_LANES:
                state.allocation_phase = 0

            validation.update_metrics(lanes, state, elapsed_seconds)
            _print_performance_report(validation, state, initial_total_queue)
            stable = stable and not validation.failure_reasons

            if stop_requested or _should_stop_run(cycle, elapsed_seconds, config):
                break

    except KeyboardInterrupt:
        if config.show_display:
            _clear()
        print("\n  Simulation stopped by user.\n")
        stable = False
    except Exception as exc:
        validation._record_failure(f"Crash detected: {exc}")
        stable = False

    return _build_result(
        validation, state, initial_total_queue, elapsed_seconds, stable, config.mode_label
    )


def _create_lanes(initial_queues: Tuple[int, int, int, int]) -> List[LaneState]:
    return [LaneState(i + 1, initial_queues[i]) for i in range(NUM_LANES)]


def _print_stress_summary(results: List[Tuple[int, Tuple[int, int, int, int], Dict[str, object]]]) -> None:
    print("\n" + "=" * 112)
    print("STRESS TEST SUMMARY")
    print("=" * 112)
    header = (
        f"{'Case':<6}{'Initial Queues':<20}{'Avg Wait':>12}{'Max Wait':>12}"
        f"{'Throughput':>14}{'Queue Red.':>14}{'Health':>10}{'Score':>10}{'Status':>14}"
    )
    print(header)
    print("-" * 112)

    for case_id, queues, result in results:
        status = "PASS" if result["validation_passed"] else "FAILED"
        print(
            f"{case_id:<6}{str(queues):<20}{result['average_wait']:>12.2f}"
            f"{result['max_wait']:>12d}{result['throughput']:>14.2f}"
            f"{result['queue_reduction']:>14d}{result['network_health']:>10.2f}"
            f"{result['controller_score']:>10.0f}{status:>14}"
        )


def run_stress_tests() -> List[Dict[str, object]]:
    print("\n" + "=" * 72)
    print("STRESS TEST MODE")
    print("=" * 72)

    results: List[Tuple[int, Tuple[int, int, int, int], Dict[str, object]]] = []
    for index, case in enumerate(STRESS_TEST_CASES, start=1):
        print(f"\nCASE {index}: {case}")
        lanes = _create_lanes(case)
        result = run_controller(
            lanes,
            RunConfig(
                max_seconds=DEFAULT_STRESS_TEST_SECONDS,
                realtime=False,
                show_display=False,
                log_to_csv=True,
                validation_output=True,
                mode_label=f"STRESS CASE {index}",
            ),
        )
        results.append((index, case, result))

    _print_stress_summary(results)
    return [result for _, _, result in results]


def long_run_test() -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("LONG RUN STABILITY TEST")
    print("=" * 72)

    result = run_controller(
        _create_lanes((100, 100, 100, 100)),
        RunConfig(
            max_seconds=LONG_RUN_SECONDS,
            realtime=False,
            show_display=False,
            log_to_csv=True,
            validation_output=True,
            mode_label="LONG RUN STABILITY TEST",
        ),
    )

    if result["stable"] and result["elapsed_seconds"] >= LONG_RUN_SECONDS:
        print("SYSTEM STABLE")
    else:
        print("SYSTEM FAILED")
        if result["validation_reason"]:
            print(f"Reason: {result['validation_reason']}")
    return result


def _prompt_initial_queues() -> List[float]:
    initial = []
    for i in range(1, NUM_LANES + 1):
        while True:
            try:
                val = float(input(f"  Lane {i} queue size (0-999): ").strip())
                if val >= 0:
                    initial.append(val)
                    break
            except ValueError:
                print("  Invalid input. Please enter a number.")
    return initial


def _prompt_menu_choice() -> str:
    while True:
        print("1. Normal Mode (Manual Input)")
        print("2. Stress Test Mode")
        print("3. Long Run Stability Test")
        print("4. API Mode (Auto-detect from YOLO Web App)")
        choice = input("Choose mode: ").strip()
        if choice in {"1", "2", "3", "4"}:
            return choice
        print("Invalid choice. Please select 1, 2, 3, or 4.\n")


def _run_api_mode() -> None:
    """
    API Mode: Fetch real vehicle counts from the Flask YOLO web app.
    No manual input needed — counts come from /api/lane/all_counts.
    """
    print("\n" + "=" * 72)
    print("  API MODE — Auto-detecting vehicles from YOLO Web App")
    print("=" * 72)
    print(f"  Connecting to Flask API at {API_BASE_URL}...")

    if not _check_api_available():
        print("\n  [FAILED] Cannot start API mode.")
        print("  Please ensure:")
        print("    1. Flask app is running: python app.py")
        print("    2. Open http://localhost:5000/dashboard in browser")
        print("    3. Assign video/live feeds to lanes L1-L4")
        print("    4. Then re-run this script and select API Mode.\n")
        return

    print("  [OK] Flask API is reachable!")

    # Show current lane statuses from the web app
    statuses = _fetch_api_lane_statuses()
    if statuses:
        print("\n  Current Lane Feed Status:")
        print("  " + "-" * 50)
        for lane_id in ['L1', 'L2', 'L3', 'L4']:
            info = statuses.get(lane_id, {})
            status = info.get('status', 'unknown')
            mode = info.get('mode', 'none') or 'none'
            count = info.get('vehicle_count', 0)
            print(f"    {lane_id}: status={status:<12} mode={mode:<8} vehicles={count}")
        print("  " + "-" * 50)

    # Fetch initial counts from YOLO API
    print("\n  Fetching initial vehicle counts from YOLO detection...")
    initial_counts = _fetch_lane_counts_from_api()
    if initial_counts is None:
        print("  [WARNING] Could not fetch counts. Using zeros as starting point.")
        initial_counts = [0, 0, 0, 0]

    print(f"  Initial counts: L1={initial_counts[0]}, L2={initial_counts[1]}, "
          f"L3={initial_counts[2]}, L4={initial_counts[3]}")
    print(f"  Polling API every {API_POLL_INTERVAL}s for updated counts...")
    print("  Press Ctrl+C to stop.\n")

    lanes = [LaneState(i + 1, initial_counts[i]) for i in range(NUM_LANES)]
    config = RunConfig(
        realtime=True,
        show_display=True,
        log_to_csv=True,
        validation_output=True,
        mode_label="API MODE (YOLO Auto-Detect)",
        api_mode=True,
    )
    run_controller(lanes, config)


def main():
    random.seed()
    print("\n" + "=" * 72)
    print("  ADAPTIVE TRAFFIC CONTROLLER v9.0 \u2014 Severe Traffic Optimised")
    print("=" * 72)
    print("  Features: Saturation Flow | Starvation Guard | Momentum AI")
    print("  Severity tiers: NORMAL(<25) / SEVERE(<45) / CRITICAL(45+)")
    print("  Tip: Enter 40-80 vehicles per lane to test severe/critical modes.")
    print("  Tip: Select API Mode (4) to auto-detect from YOLO web app.\n")
    
    # Initialize MQTT connection
    if MQTT_AVAILABLE:
        print("[INFO] Initializing MQTT publisher...")
        mqtt_publisher.connect_mqtt()
    
    choice = _prompt_menu_choice()

    try:
        if choice == "1":
            initial = _prompt_initial_queues()
            lanes = [LaneState(i + 1, initial[i]) for i in range(NUM_LANES)]
            run_controller(lanes, RunConfig())
        elif choice == "2":
            run_stress_tests()
        elif choice == "3":
            long_run_test()
        elif choice == "4":
            _run_api_mode()
    finally:
        # Gracefully disconnect MQTT
        if MQTT_AVAILABLE:
            print("\n[INFO] Disconnecting MQTT publisher...")
            mqtt_publisher.disconnect_mqtt()

if __name__ == "__main__":
    main()
