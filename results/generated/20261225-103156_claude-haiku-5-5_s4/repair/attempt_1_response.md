The error came from `from collections import deque`, which isn't allowed. I replaced the `deque` with a plain list and an index pointer. The logic is otherwise unchanged.

```python
import math


def _shortest_path_distance(start, goal, walls, grid_size):
    """BFS shortest-path length from start to goal avoiding walls.
    Returns None if the goal is unreachable. Uses only plain Python."""
    if start == goal:
        return 0
    visited = {start}
    # Use a plain list as a FIFO queue (collections is not allowed).
    queue = [(start, 0)]
    head = 0
    # Moves: up, right, down, left (same convention as the environment)
    moves = ((-1, 0), (0, 1), (1, 0), (0, -1))
    while head < len(queue):
        (r, c), d = queue[head]
        head += 1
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