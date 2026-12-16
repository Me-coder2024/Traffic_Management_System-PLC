# Traffic signal scheduling with YOLO

This project uses vehicle counts to allocate green time in a traffic simulation.

A busy lane needs more green time, but a quieter lane can wait indefinitely if priority depends only on demand. The controller handles those decisions in separate functions.

## Approach

The detection code uses YOLOv8x. The controller turns vehicle counts into a share of a 60-second window and clamps the result to 10–60 seconds. A lane with three of four vehicles gets 45 seconds. With no vehicles, the function returns 10 seconds.

The fairness rule adds 1,000 priority points once a lane has waited at least 90 seconds. This changes the priority ranking. It does not guarantee a maximum wait of 90 seconds.

## Check the scheduler

From the repository root, run this Python 3 check. It reads the two scheduling modules directly, so no camera, MQTT broker or model download is needed.

```bash
python3 -I - <<'PY'
from runpy import run_path
green = run_path("traffic_controller/signal_scheduler.py")["calculate_green_time"]
guard = run_path("traffic_controller/fairness_balancer.py")["apply_starvation_guard"]
assert green("A", {"A": 3, "B": 1}) == 45
assert green("A", {"A": 0, "B": 0}) == 10
assert guard({"A": 2, "B": 4}, {"A": 90, "B": 89}) == {"A": 1002, "B": 4}
print("Three scheduling checks passed")
PY
```

The expected output is `Three scheduling checks passed`.

## Repository guide

- [signal_scheduler.py](./traffic_controller/signal_scheduler.py)
- [fairness_balancer.py](./traffic_controller/fairness_balancer.py)
- [test_fairness.py](./tests/test_fairness.py)

## Limitations and next steps

The checks cover scheduling rules. To measure traffic impact, replay the same vehicle arrivals under fixed and adaptive timings and compare median and maximum wait.
