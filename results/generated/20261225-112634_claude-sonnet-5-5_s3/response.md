## What the task means

- **Goal:** reach `goal_pos` in as few steps as possible (the episode is truncated after 40 steps).
- **Undesired event:** bumping into a wall or the border (`info["collision"]`). The agent stays in place and wastes a step, so this should be penalized explicitly.
- **Speed:** every step has a small cost, so shorter paths score higher.
- **Progress:** walls can make Manhattan distance misleading, because a cell that looks closer may be a dead end. I therefore compute the true shortest-path distance to the goal with a BFS over free cells, and use its decrease as potential-based shaping, `φ(s) = -dist(s)`. This rewards real progress without changing which policy is optimal.

## Reward design

| Component | Value |
|---|---|
| Progress shaping | `1.0 * (d(s) - 0.99 * d(s'))`, which is about +1 for a step closer and about -1 for a step away |
| Step cost | -0.1 per step |
| Collision penalty | -1.0 |
| Goal bonus | +20 when `reached_goal` is true |

Moving closer to the goal nets about +0.9 per step. A collision nets about -1.1, a move away about -1.1, and reaching the goal pays a large bonus. The BFS is cheap on a 7×7 grid, and the function stays pure.

```python
import math
import numpy as np


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    # --- helper: BFS shortest-path distance from every free cell to the goal ---
    def bfs_distances(goal, walls, n):
        dist = {goal: 0}
        queue = [goal]
        head = 0
        while head < len(queue):
            r, c = queue[head]
            head += 1
            for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n and (nr, nc) not in walls and (nr, nc) not in dist:
                    dist[(nr, nc)] = dist[(r, c)] + 1
                    queue.append((nr, nc))
        return dist

    n = int(state["grid_size"])
    walls = state["walls"]
    goal = tuple(next_state["goal_pos"])
    pos = tuple(state["agent_pos"])
    next_pos = tuple(next_state["agent_pos"])

    dist = bfs_distances(goal, walls, n)

    # Fallback to Manhattan distance if a cell is unreachable (should not normally happen)
    def d(p):
        if p in dist:
            return float(dist[p])
        return float(abs(p[0] - goal[0]) + abs(p[1] - goal[1]))

    gamma = 0.99
    # 1. Progress: potential-based shaping with phi = -shortest_path_distance
    progress = 1.0 * (d(pos) - gamma * d(next_pos))

    # 2. Goal bonus
    goal_bonus = 20.0 if info.get("reached_goal", False) else 0.0

    # 3. Penalty for bumping into walls / border
    collision_penalty = -1.0 if info.get("collision", False) else 0.0

    # 4. Small per-step cost to encourage short paths
    step_cost = -0.1

    reward = progress + goal_bonus + collision_penalty + step_cost
    if not math.isfinite(reward):
        return 0.0
    return float(reward)
```