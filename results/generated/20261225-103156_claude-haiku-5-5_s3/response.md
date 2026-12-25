## 1. What the task means

The agent starts somewhere in a 7×7 grid with walls and must reach the goal cell. The phrase "as quickly as possible" means the reward should favor **short paths**, so the agent should take as few steps as it can. "Without bumping into walls" means a move into a wall or the border is a wasted step: the agent stays put, so it costs time without making progress. The episode also has a 40-step limit, so wasted steps can make the goal unreachable before time runs out.

To translate this into a reward:

1. **Progress:** reward each step that reduces the shortest-path distance to the goal. I use BFS distance over the non-wall cells rather than Manhattan distance, because walls can make the straight-line distance misleading.
2. **Goal bonus:** a large one-time reward when `info["reached_goal"]` is True.
3. **Collision penalty:** a penalty when `info["collision"]` is True. A collision already yields zero progress, so this penalty makes wall bumps actively bad rather than merely neutral.
4. **Step cost:** a small constant cost per step to encourage short paths.

## 2. The reward function

```python
import math
import numpy as np


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    # ---- Reward coefficients (my design choices) ----
    PROGRESS_SCALE = 1.0    # reward per cell of shortest-path distance reduced
    GOAL_BONUS = 10.0       # one-time bonus for reaching the goal
    COLLISION_PENALTY = 0.5 # penalty for bumping into a wall or border
    STEP_COST = 0.05        # per-step cost to favour short paths

    grid_size = int(state["grid_size"])
    walls = state["walls"]
    goal = tuple(state["goal_pos"])

    def shortest_distance(start, target):
        # BFS over free cells (4-connectivity) from target to start.
        # Pure function: uses only local variables.
        start = tuple(start)
        target = tuple(target)
        if start == target:
            return 0
        visited = {target}
        frontier = [target]
        dist = 0
        while frontier:
            dist += 1
            new_frontier = []
            for r, c in frontier:
                for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < grid_size and 0 <= nc < grid_size):
                        continue
                    if (nr, nc) in walls or (nr, nc) in visited:
                        continue
                    if (nr, nc) == start:
                        return dist
                    visited.add((nr, nc))
                    new_frontier.append((nr, nc))
            frontier = new_frontier
        # Goal unreachable from start: fall back to Manhattan distance.
        return abs(start[0] - target[0]) + abs(start[1] - target[1])

    # Distance to goal before and after the action
    prev_dist = shortest_distance(state["agent_pos"], goal)
    next_dist = shortest_distance(next_state["agent_pos"], goal)

    # 1. Progress: positive if the agent got closer, negative if farther.
    #    A collision leaves the agent in place, so this term is 0 for it.
    progress = PROGRESS_SCALE * float(prev_dist - next_dist)

    reward = progress

    # 2. Step cost: encourages short paths.
    reward -= STEP_COST

    # 3. Collision penalty: wall or border bump wastes a step.
    if info.get("collision", False):
        reward -= COLLISION_PENALTY

    # 4. Goal bonus: reaching the goal ends the task successfully.
    if info.get("reached_goal", False):
        reward += GOAL_BONUS

    # Guarantee a finite float
    if not math.isfinite(reward):
        reward = 0.0
    return float(reward)
```

```python
# (Complete code block is the same as above; the function is self-contained,
#  with its only imports being `math` and `numpy as np`.)
```

Note: I put the full, complete code in the single block above, and the second block is only a reminder that it is the same function. You can use just the first block.