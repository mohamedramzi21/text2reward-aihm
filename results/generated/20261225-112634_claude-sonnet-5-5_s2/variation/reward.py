import math
import numpy as np


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    # --- hyperparameters ---
    GOAL_BONUS = 10.0       # reward for reaching the goal
    COLLISION_PENALTY = 0.5 # extra penalty for bumping into a wall/border
    STEP_COST = 0.05        # small per-step cost -> encourages short paths
    PROGRESS_SCALE = 0.5    # weight of the shaping term
    GAMMA = 0.99            # discount used in potential-based shaping

    n = int(next_state.get("grid_size", 7))
    walls = next_state["walls"]
    goal = tuple(next_state["goal_pos"])

    # --- wall-aware shortest-path distances to the goal (BFS from the goal) ---
    dist = {goal: 0}
    frontier = [goal]
    while frontier:
        new_frontier = []
        for (r, c) in frontier:
            d = dist[(r, c)]
            for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n and (nr, nc) not in walls and (nr, nc) not in dist:
                    dist[(nr, nc)] = d + 1
                    new_frontier.append((nr, nc))
        frontier = new_frontier

    def path_dist(pos):
        pos = tuple(pos)
        if pos in dist:
            return float(dist[pos])
        # fallback (e.g. unreachable cell): Manhattan distance
        return float(abs(pos[0] - goal[0]) + abs(pos[1] - goal[1]))

    d_cur = path_dist(state["agent_pos"])
    d_next = path_dist(next_state["agent_pos"])

    # --- 1. progress: potential-based shaping with potential = -distance ---
    progress = PROGRESS_SCALE * (d_cur - GAMMA * d_next)

    # --- 2. goal bonus ---
    bonus = GOAL_BONUS if info.get("reached_goal", False) else 0.0

    # --- 3. collision penalty ---
    penalty = -COLLISION_PENALTY if info.get("collision", False) else 0.0

    # --- 4. step cost ---
    step_cost = -STEP_COST

    reward = progress + bonus + penalty + step_cost
    if not math.isfinite(reward):
        return 0.0
    return float(reward)
