## 1. What the task means

The agent starts somewhere on a 7×7 grid and must reach the goal cell. It has four actions (up, right, down, left). Walls block movement: if the agent tries to enter a wall or leave the grid, it stays where it is and `info["collision"]` is `True`. The episode ends when the goal is reached or after 40 steps.

"As quickly as possible without bumping into walls" implies four things:

1. **Get closer to the goal.** Reward progress along the shortest feasible path. Because of walls, straight-line (Manhattan) distance can be misleading, so I use the true shortest-path distance found by breadth-first search (BFS).
2. **Reach the goal.** Give a large bonus when `info["reached_goal"]` is `True`.
3. **Avoid collisions.** Penalize wall or border bumps. A bump wastes a step and produces no progress.
4. **Be fast.** Charge a small cost per step so that shorter paths earn higher returns.

## 2. Reward design

- **Progress:** `d_prev - d_next`, where `d` is the BFS shortest-path distance to the goal. Moving closer gives a positive reward, moving away gives a negative one. This is a potential-based shaping term, so it does not change the optimal policy.
- **Goal bonus:** `+10` on reaching the goal.
- **Collision penalty:** `-1` per bump.
- **Step cost:** `-0.05` per step.

If the goal is unreachable from a cell (for example, it is walled off), the BFS returns `None`. In that case the progress term is set to `0.0` so the reward stays finite.

## 3. Code

```python
import math
from collections import deque


def _shortest_path_distance(start, goal, walls, grid_size):
    """BFS shortest-path length from start to goal avoiding walls.
    Returns None if the goal is unreachable. Uses only plain Python."""
    if start == goal:
        return 0
    visited = {start}
    queue = deque([(start, 0)])
    # Moves: up, right, down, left (same convention as the environment)
    moves = ((-1, 0), (0, 1), (1, 0), (0, -1))
    while queue:
        (r, c), d = queue.popleft()
        for dr, dc in moves:
            nxt = (r + dr, c + dc)
            nr, nc = nxt
            # Stay inside the grid and avoid walls
            if not (0 <= nr < grid_size and 0 <= nc < grid_size):
                continue
            if nxt in walls or nxt in visited:
                continue
            if nxt == goal:
                return d + 1
            visited.add(nxt)
            queue.append((nxt, d + 1))
    return None  # goal unreachable from start


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    # --- Parameters (tunable weights) ---
    PROGRESS_WEIGHT = 1.0    # reward per cell of shortest-path progress
    GOAL_BONUS = 10.0        # bonus for reaching the goal
    COLLISION_PENALTY = 1.0  # penalty for bumping into a wall or border
    STEP_COST = 0.05         # small per-step cost to favor short paths

    grid_size = int(state["grid_size"])
    walls = frozenset(state["walls"])
    goal = tuple(state["goal_pos"])
    prev_pos = tuple(state["agent_pos"])
    new_pos = tuple(next_state["agent_pos"])

    # --- 1. Progress toward the goal (shortest-path distance) ---
    d_prev = _shortest_path_distance(prev_pos, goal, walls, grid_size)
    d_next = _shortest_path_distance(new_pos, goal, walls, grid_size)
    if d_prev is None or d_next is None:
        # Goal unreachable from here: no meaningful progress signal
        progress = 0.0
    else:
        # Positive when closer, negative when farther, zero on collision
        progress = PROGRESS_WEIGHT * float(d_prev - d_next)

    # --- 2. Goal bonus ---
    goal_term = GOAL_BONUS if info.get("reached_goal", False) else 0.0

    # --- 3. Collision penalty (wall or border bump) ---
    collision_term = -COLLISION_PENALTY if info.get("collision", False) else 0.0

    # --- 4. Step cost (encourages short paths) ---
    step_term = -STEP_COST

    reward = progress + goal_term + collision_term + step_term

    # Guarantee a finite float
    if not math.isfinite(reward):
        return 0.0
    return float(reward)
```