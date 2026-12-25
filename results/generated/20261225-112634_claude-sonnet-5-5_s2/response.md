## What the task means

The agent must reach the goal cell in as few steps as possible, and it should not bump into walls or the border. A collision wastes a step and is the undesired event here. The reward therefore has four parts:

1. **Progress:** potential-based shaping, with the potential equal to the negative wall-aware shortest-path distance to the goal. I use a BFS from the goal rather than Manhattan distance, because walls can make Manhattan distance misleading and cause the agent to get stuck in dead ends. Potential-based shaping also does not change which policy is optimal.
2. **Goal bonus:** a large positive reward when the goal is reached.
3. **Collision penalty:** a moderate negative reward when `info["collision"]` is true.
4. **Step cost:** a small negative reward every step, so shorter paths score higher.

On the scale, a step toward the goal gives about +0.45, a step away gives about -0.55, and a collision gives about -0.55. Reaching the goal adds +10.

```python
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
```