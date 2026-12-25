## 1. What the task means

The goal is to get the agent from its start cell to the goal cell in as few steps as possible, without moving into walls. This breaks into four requirements:

- **Reach the goal.** The episode ends there, so a large bonus should mark success.
- **Be fast.** Each step should cost a small amount, so shorter paths earn more total reward.
- **Make progress.** Each step should move the agent closer to the goal in terms of the true path length. Walls can make straight-line distance misleading, so I measure distance with breadth-first search (BFS) over the free cells. This gives the shortest feasible path length.
- **Avoid walls.** A move into a wall or the border is a collision. The agent does not move, so it makes no progress, and it should receive a penalty.

The reward has four parts: a progress term (the decrease in shortest-path distance), a goal bonus, a collision penalty, and a per-step cost.

## 2. Reward function

```python
import math
import numpy as np


def _bfs_distance(start: tuple, goal: tuple, walls, grid_size: int):
    """Shortest path length (in moves) from start to goal avoiding walls.
    Returns None if the goal is unreachable. Uses only plain Python containers."""
    if start == goal:
        return 0
    moves = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left
    visited = {start}
    frontier = [start]
    dist = 0
    while frontier:
        dist += 1
        next_frontier = []
        for r, c in frontier:
            for dr, dc in moves:
                nr, nc = r + dr, c + dc
                cell = (nr, nc)
                if not (0 <= nr < grid_size and 0 <= nc < grid_size):
                    continue  # outside the grid
                if cell in walls or cell in visited:
                    continue  # wall or already explored
                if cell == goal:
                    return dist
                visited.add(cell)
                next_frontier.append(cell)
        frontier = next_frontier
    return None  # goal unreachable


def _distance_to_goal(pos: tuple, goal: tuple, walls, grid_size: int) -> float:
    """Shortest-path distance to goal; falls back to Manhattan distance
    if no path exists (keeps the value finite)."""
    d = _bfs_distance(pos, goal, walls, grid_size)
    if d is None:
        d = abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])
    return float(d)


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    # ---- Weights (local constants, no globals) ----
    progress_weight = 1.0     # reward per cell of shortest-path distance closed
    goal_bonus = 10.0         # large bonus for reaching the goal
    collision_penalty = 1.0   # subtracted when the agent bumps a wall or border
    step_cost = 0.1           # small per-step cost to favor short paths

    walls = state["walls"]
    grid_size = state["grid_size"]
    goal = state["goal_pos"]

    # ---- 1. Progress towards the goal (shortest-path distance decrease) ----
    # A collision leaves the agent in place, so this term is 0 for collisions.
    d_prev = _distance_to_goal(state["agent_pos"], goal, walls, grid_size)
    d_next = _distance_to_goal(next_state["agent_pos"], goal, walls, grid_size)
    progress = progress_weight * (d_prev - d_next)

    # ---- 2. Goal bonus ----
    bonus = goal_bonus if info.get("reached_goal", False) else 0.0

    # ---- 3. Penalty for undesired events (wall / border collision) ----
    penalty = -collision_penalty if info.get("collision", False) else 0.0

    # ---- 4. Per-step cost ----
    cost = -step_cost

    reward = progress + bonus + penalty + cost

    # Safety: always return a finite float
    if not math.isfinite(reward):
        return 0.0
    return float(reward)
```