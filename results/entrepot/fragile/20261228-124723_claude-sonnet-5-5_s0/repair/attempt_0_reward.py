import math
import numpy as np


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    reward = 0.0

    # 1. Progress toward the goal (potential-based on shortest-path distance).
    #    Kept small so it never justifies stepping on rough floor.
    d_before = float(state["distance"])
    d_after = float(next_state["distance"])
    reward += 0.1 * (d_before - d_after)

    # 2. Goal bonus
    if info.get("reached_goal", False):
        reward += 10.0

    # 3. Penalties for undesired events
    # Rough floor: strong penalty per step spent on it, larger than the cost of
    # a long detour (step cost 0.05 * ~20 steps = 1.0 < 2.0), so the robot
    # prefers a longer path over crossing rough floor.
    if info.get("on_rough", False):
        reward -= 2.0

    # Collision with rack / border: mild penalty
    if info.get("collision", False):
        reward -= 0.1

    # 4. Small cost per step to avoid wandering
    reward -= 0.05

    reward = float(reward)
    if not math.isfinite(reward):
        return 0.0
    return reward
