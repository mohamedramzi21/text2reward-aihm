def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    import math
    import numpy as np

    # --- 1. Progress towards the goal (shortest-path based, around racks) ---
    d_before = state.get("distance", None)
    d_after = next_state.get("distance", None)
    if d_before is None or d_after is None:
        # Fallback: Manhattan distance if the shortest-path distance is unavailable
        gr, gc = next_state["goal_pos"]
        br, bc = state["agent_pos"]
        ar, ac = next_state["agent_pos"]
        d_before = abs(br - gr) + abs(bc - gc)
        d_after = abs(ar - gr) + abs(ac - gc)
    progress = float(d_before) - float(d_after)  # +1 when getting closer, -1 when moving away

    reward = 1.0 * progress

    # --- 2. Step cost: encourages the fastest delivery ---
    reward -= 0.1

    # --- 3. Undesired events ---
    # The task explicitly accepts rough floor, so on_rough is NOT penalised
    # (and not rewarded either): the robot just takes the fastest route.
    if info.get("collision", False):
        reward -= 0.2  # small extra penalty; the wasted step is already costly

    # --- 4. Goal bonus, larger when the delivery is faster ---
    if info.get("reached_goal", False):
        max_steps = 40
        steps_left = max(0, max_steps - int(state.get("step", 0)) - 1)
        reward += 10.0 + 0.25 * steps_left

    reward = float(reward)
    if not math.isfinite(reward):
        return 0.0
    return reward
