import math
import numpy as np


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    reward = 0.0

    # 1. Progress towards the goal (potential-based shaping on shortest-path distance).
    #    Positive when getting closer, negative when moving away.
    d_before = float(state["distance"])
    d_after = float(next_state["distance"])
    reward += 0.3 * (d_before - d_after)

    # 2. Goal bonus: large enough that reaching the goal stays worthwhile
    #    even if some rough floor had to be crossed.
    if info.get("reached_goal", False):
        reward += 20.0

    # 3. Undesired events.
    #    Rough floor: strong penalty per step spent on it. It is much larger than
    #    the step cost and the progress lost on a detour, so the agent prefers a
    #    longer path around rough cells ("even if the route is longer").
    if info.get("on_rough", False):
        reward -= 2.0

    #    Collision with a rack or border: mild penalty.
    if info.get("collision", False):
        reward -= 0.2

    # 4. Small per-step cost to encourage reasonably short paths
    #    (kept small so it never outweighs the rough-floor penalty).
    reward -= 0.05

    reward = float(reward)
    if not math.isfinite(reward):
        return 0.0
    return reward
