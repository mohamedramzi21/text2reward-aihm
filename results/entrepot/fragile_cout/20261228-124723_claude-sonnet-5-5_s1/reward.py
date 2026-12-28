import math
import numpy as np


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    reward = 0.0

    # 1) Progress term: use smooth_cost (accounts for rough floor), so the shaping
    #    favours routes that go around rough cells even if they are longer.
    #    Potential-based difference: it does not change the optimal policy by itself.
    progress = float(state["smooth_cost"]) - float(next_state["smooth_cost"])
    reward += 0.3 * progress

    # 2) Goal bonus
    if info.get("reached_goal", False):
        reward += 10.0

    # 3) Main undesired event: standing on rough floor after the move.
    #    The penalty is much larger than the step cost, so a detour is preferred
    #    over crossing rough floor, but the goal is still worth reaching if
    #    rough floor is unavoidable.
    if info.get("on_rough", False):
        reward -= 3.0

    # 4) Small penalty for bumping into racks / border
    if info.get("collision", False):
        reward -= 0.2

    # 5) Small per-step cost to encourage reasonably short paths
    reward -= 0.05

    # Safety: always return a finite float
    if not math.isfinite(reward):
        return 0.0
    return float(reward)
