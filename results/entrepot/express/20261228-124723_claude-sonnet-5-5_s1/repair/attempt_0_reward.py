def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    import math
    import numpy as np  # available if needed

    reward = 0.0

    # 1. Progress toward the goal: reduction in shortest-path distance (around racks).
    #    Potential-based shaping, so it does not change the optimal policy.
    d_before = float(state["distance"])
    d_after = float(next_state["distance"])
    reward += 1.0 * (d_before - d_after)

    # 2. Bonus for delivering the parcel (reaching the goal dock).
    if info.get("reached_goal", False):
        reward += 20.0

    # 3. Undesired events:
    #    - Collisions waste a step, so add a small extra penalty.
    #    - Rough floor is explicitly allowed by the task ("even if you have to
    #      cross rough floor"), so info["on_rough"] is NOT penalized.
    if info.get("collision", False):
        reward -= 0.2

    # 4. Small per-step cost to encourage the fastest delivery.
    reward -= 0.1

    # Make sure the result is a finite float.
    if not math.isfinite(reward):
        reward = 0.0
    return float(reward)
