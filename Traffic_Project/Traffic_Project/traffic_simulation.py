import time
import os
import random

class TrafficLane:
    def __init__(self, lane_id, initial_vehicles):
        self.lane_id = lane_id
        self.vehicles = initial_vehicles
        self.waiting_time = 0
        self.signal = "RED"
        self.score = 0.0
        self.rank_name = ""
        self.rank = 0

    def get_congestion_level(self):
        if self.vehicles < 5:
            return "Low"
        elif self.vehicles < 15:
            return "Medium"
        else:
            return "High"

def clear_console():
    os.system('cls' if os.name == 'nt' else 'clear')

def calculate_score(lane):
    # Score_i = (Vehicles_i * 0.7) + (WaitingTime_i * 0.3)
    return (lane.vehicles * 0.7) + (lane.waiting_time * 0.3)

def get_priority_order(lanes):
    """
    Implements Custom Ranking Strategy:
    - MAX traffic
    - MIN traffic
    - Closest to AVERAGE traffic
    - Remaining is last
    """
    pool = list(lanes)
    
    max_lane = max(pool, key=lambda x: x.vehicles)
    pool.remove(max_lane)
    
    min_lane = min(pool, key=lambda x: x.vehicles)
    pool.remove(min_lane)
    
    avg_traffic = sum(l.vehicles for l in lanes) / 4.0
    closest_to_avg = min(pool, key=lambda x: abs(x.vehicles - avg_traffic))
    pool.remove(closest_to_avg)
    
    remaining_lane = pool[0]
    
    max_lane.rank_name = "Max Traffic"
    min_lane.rank_name = "Min Traffic"
    closest_to_avg.rank_name = "Closest Avg"
    remaining_lane.rank_name = "Remaining"
    
    # FIX #5: MIN and CLOSEST-AVG were swapped vs the docstring.
    # Correct order: MAX(1) → MIN(2) → CLOSEST-AVG(3) → REMAINING(4)
    return {
        max_lane.lane_id: 1,
        min_lane.lane_id: 2,
        closest_to_avg.lane_id: 3,
        remaining_lane.lane_id: 4
    }

def update_scores_and_ranks(lanes):
    for lane in lanes:
        lane.score = calculate_score(lane)
        
    ranks = get_priority_order(lanes)
    for lane in lanes:
        lane.rank = ranks[lane.lane_id]

def choose_lane(lanes, previous_green_lane_id):
    # FIX #7: Cooldown must NOT apply when all other lanes are empty — otherwise
    # the only lane with vehicles would be permanently blocked by the fairness rule.
    # Only penalise the previous lane if there is a viable alternative.
    non_prev = [l for l in lanes if l.lane_id != previous_green_lane_id]
    has_viable_alternative = any(l.vehicles > 0 for l in non_prev)

    sorted_lanes = sorted(
        lanes,
        key=lambda x: (
            # Deprioritise previous lane only when alternatives exist
            (x.lane_id == previous_green_lane_id) if has_viable_alternative else 0,
            -x.score,
            x.rank,
        ),
    )
    return sorted_lanes[0]

def update_waiting_time(lanes):
    for lane in lanes:
        if lane.signal == "RED":
            lane.waiting_time += 1
        elif lane.signal == "GREEN":
            lane.waiting_time = 0

def display(lanes, remaining_timer, tick):
    clear_console()
    print(f"=== REAL-TIME ADAPTIVE TRAFFIC SIGNAL SIMULATION ===")
    print(f"Time Step: {tick}s | Mode: Adaptive Windows | Discharge Rate: 0.4 veh/s")
    print("-" * 105)
    print(f"{'Lane':<6} | {'Signal':<7} | {'Timer':<6} | {'Vehicles':<9} | {'Wait (s)':<9} | {'Score':<6} | {'Congestion':<11} | {'Category Rank':<15}")
    print("-" * 105)
    for lane in lanes:
        timer_str = f"{remaining_timer}s" if lane.signal == "GREEN" else "-"
        print(f"Lane {lane.lane_id:<1} | {lane.signal:<7} | {timer_str:<6} | {lane.vehicles:<9.1f} | {lane.waiting_time:<9} | {lane.score:<6.1f} | {lane.get_congestion_level():<11} | {lane.rank_name:<15}")
    print("-" * 105)
    print("Press Ctrl+C to stop the simulation.")

def get_user_input():
    print("=== ADAPTIVE TRAFFIC SIGNAL SYSTEM INITIALIZATION ===")
    print("Enter the initial number of vehicles for each lane (e.g., 10, 20, etc).")
    lanes = []
    for i in range(1, 5):
        while True:
            try:
                vehicles = float(input(f"Lane {i} vehicles: "))
                if vehicles < 0:
                    print("Please enter a positive number.")
                    continue
                lanes.append(TrafficLane(i, vehicles))
                break
            except ValueError:
                print("Invalid input! Please enter a number.")
    return lanes

def main():
    lanes = get_user_input()
    
    tick = 0
    discharge_rate = 0.4 
    
    # Initialize first cycle
    update_scores_and_ranks(lanes)
    best_lane = choose_lane(lanes, None)
    current_green_lane = best_lane
    current_green_lane.signal = "GREEN"
    
    # Calculate dynamic window (5 - 10 seconds based on demand)
    window = max(5, min(10, int(best_lane.vehicles / discharge_rate)))
    if best_lane.vehicles < 1:
        window = 5
    remaining_timer = window

    while True:
        update_scores_and_ranks(lanes)
        display(lanes, remaining_timer, tick)
        
        time.sleep(1)
        tick += 1
        remaining_timer -= 1
        
        # Traffic flow model (vehicles clear slowly during green)
        if current_green_lane and current_green_lane.vehicles > 0:
            current_green_lane.vehicles = max(0.0, current_green_lane.vehicles - discharge_rate)
            
        # FIX #6: Only add arrivals to RED lanes. Adding arrivals to the green lane
        # the same tick it discharges partially cancels clearance and inflates counts.
        for lane in lanes:
            if lane.signal != "GREEN":
                lane.vehicles += random.uniform(0.0, 0.15)
            
        update_waiting_time(lanes)
        
        # End of current adaptive window
        if remaining_timer <= 0:
            current_green_lane.signal = "RED"
            prev_id = current_green_lane.lane_id
            
            # Re-evaluate logic for next window
            update_scores_and_ranks(lanes) 
            best_lane = choose_lane(lanes, prev_id)
            current_green_lane = best_lane
            current_green_lane.signal = "GREEN"
            
            # Smart determination of green window length
            window = max(5, min(10, int(best_lane.vehicles / discharge_rate)))
            if best_lane.vehicles < 1:
                window = 5
            remaining_timer = window

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nSimulation stopped by user.")
