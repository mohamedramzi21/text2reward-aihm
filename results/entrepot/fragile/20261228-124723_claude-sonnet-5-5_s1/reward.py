import math
import numpy as np


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    reward = 0.0

    # 1. Progress toward the goal (shortest-path distance around racks).
    #    Small scale so that it never outweighs the rough-floor penalty.
    d_before = float(state.get("distance", 0))
    d_after = float(next_state.get("distance", 0))
    reward += 0.1 * (d_before - d_after)

    # 2. Goal bonus: delivering the parcel remains the main objective.
    if info.get("reached_goal", False):
        reward += 20.0

    # 3. Penalty for driving on rough floor (the undesired event).
    #    Larger than any plausible detour cost (<= ~40 steps * 0.02) plus the
    #    progress gain of a rough shortcut, so the robot prefers a longer
    #    rough-free path whenever one exists.
    if info.get("on_rough", False):
        reward -= 1.5

    # 4. Mild collision penalty (hitting a rack or the border).
    if info.get("collision", False):
        reward -= 0.2

    # 5. Small per-step cost to keep paths short among safe ones.
    reward -= 0.02

    if not math.isfinite(reward):
        return 0.0
    return float(reward)
