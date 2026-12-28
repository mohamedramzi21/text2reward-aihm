import math
import numpy as np


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    # Weights
    progress_weight = 1.0    # reward per cell of shortest-path progress
    step_cost = 0.1          # small cost per step -> favors speed
    collision_penalty = 0.2  # bumping into racks/border wastes a step
    goal_bonus = 10.0        # delivery bonus

    reward = 0.0

    # 1. Progress toward the goal, measured with the true shortest-path distance
    #    (around racks). Rough floor is NOT penalized: the task explicitly
    #    allows crossing it if it makes delivery faster.
    d_before = float(state["distance"])
    d_after = float(next_state["distance"])
    reward += progress_weight * (d_before - d_after)

    # 2. Constant per-step cost to encourage the shortest delivery time
    reward -= step_cost

    # 3. Small penalty for collisions (no movement, wasted step)
    if info.get("collision", False):
        reward -= collision_penalty

    # 4. Bonus when the parcel is delivered
    if info.get("reached_goal", False):
        reward += goal_bonus

    # on_rough is intentionally ignored (no penalty, no bonus).

    reward = float(reward)
    if not math.isfinite(reward):
        return 0.0
    return reward
