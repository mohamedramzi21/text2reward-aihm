def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    import math
    import numpy as np

    # --- Read quantities safely ---
    sc_before = float(state.get("smooth_cost", 0))
    sc_after = float(next_state.get("smooth_cost", 0))

    collision = bool(info.get("collision", False))
    reached = bool(info.get("reached_goal", False))
    on_rough = bool(info.get("on_rough", False))

    # --- 1. Progress on the rough-aware cost (potential-based shaping) ---
    # A move costs 1, plus 4 if it ends on rough floor (same as smooth_cost definition).
    # Subtracting the real cost of the move taken makes the term:
    #   = 0 for an optimal move (rough or not), < 0 for a wasteful move.
    # So stepping on rough floor is never rewarded as "progress".
    move_cost = 1.0 + (4.0 if on_rough else 0.0)
    progress = (sc_before - sc_after) - move_cost
    reward = 0.2 * progress

    # --- 2. Goal bonus ---
    if reached:
        reward += 10.0

    # --- 3. Penalties for undesired events ---
    # Extra penalty on rough floor, so a longer smooth path is preferred.
    if on_rough:
        reward -= 0.5
    # Small penalty for hitting a rack / border
    if collision:
        reward -= 0.2

    # --- 4. Small per-step cost ---
    reward -= 0.05

    # Ensure finite float
    reward = float(np.clip(reward, -100.0, 100.0))
    if not math.isfinite(reward):
        reward = 0.0
    return reward
