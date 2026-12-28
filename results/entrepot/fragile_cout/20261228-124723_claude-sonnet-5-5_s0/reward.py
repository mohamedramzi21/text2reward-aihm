import math
import numpy as np


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    reward = 0.0

    # 1) Progress: potential-based shaping on the smooth cost (phi = -smooth_cost).
    #    Using smooth_cost (not plain distance) already steers toward smooth routes.
    #    The sum of this term over an episode is path-independent, so it only guides.
    prev_cost = float(state["smooth_cost"])
    next_cost = float(next_state["smooth_cost"])
    reward += 0.5 * (prev_cost - next_cost)

    # 2) Goal bonus: delivering the parcel is the main objective.
    if info.get("reached_goal", False):
        reward += 20.0

    # 3) Rough floor penalty: strong, so that a longer smooth detour is preferred
    #    over a shorter path through rough floor (3.0 >> 0.1 step cost).
    if info.get("on_rough", False):
        reward -= 3.0

    # 4) Collision penalty: small, the robot just wastes a step.
    if info.get("collision", False):
        reward -= 0.3

    # 5) Small per-step cost to encourage short paths among equally smooth ones.
    reward -= 0.1

    reward = float(reward)
    if not math.isfinite(reward):
        return 0.0
    return reward
