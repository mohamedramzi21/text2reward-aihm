## 1. What the task means

The agent starts somewhere on a 7×7 grid and must reach a goal cell. Its path should be as short as possible, and it must not waste steps bumping into walls or the border. Three things follow from this:

- **Goal is the objective.** Reaching the goal is what matters most, so it needs a clear positive reward.
- **Speed matters.** Every step costs something, so the agent prefers shorter paths. Reaching the goal sooner should pay more than reaching it later.
- **Walls must be respected.** A collision leaves the agent in place, wasting a step, so it should be penalized. Because walls can block the direct route, the distance used for progress should be the true shortest path around walls, not straight-line (Manhattan) distance. Otherwise the agent may be rewarded for moving toward a wall that blocks it.

So the reward has four parts: progress along the shortest path, a goal bonus that is larger when more steps remain, a collision penalty, and a small per-step cost.

## 2. Reward function

```python
import math
import numpy as np


def _shortest_path_distance(start, goal, walls, grid_size):
    """
    Breadth-first search over free cells. Returns the number of moves needed
    to get from start to goal around walls, or None if goal is unreachable.
    Uses only plain Python containers, so no extra imports are needed.
    """
    if start == goal:
        return 0
    # Moves in the same order as the environment: up, right, down, left.
    moves = ((-1, 0), (0, 1), (1, 0), (0, -1))
    dist = {start: 0}
    queue = [start]
    head = 0
    while head < len(queue):
        r, c = queue[head]
        head += 1
        for dr, dc in moves:
            nxt = (r + dr, c + dc)
            nr, nc = nxt
            inside = 0 <= nr < grid_size and 0 <= nc < grid_size
            if inside and nxt not in walls and nxt not in dist:
                dist[nxt] = dist[(r, c)] + 1
                if nxt == goal:
                    return dist[nxt]
                queue.append(nxt)
    return None


def _distance(pos, goal, walls, grid_size):
    """Wall-aware distance as a float. Falls back to Manhattan distance if unreachable."""
    d = _shortest_path_distance(pos, goal, walls, grid_size)
    if d is None:
        # Should not happen in a solvable grid; keep the value finite anyway.
        d = abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])
    return float(d)


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    # Constants (tunable weights)
    PROGRESS_WEIGHT = 1.0    # reward per cell of shortest-path progress
    GOAL_BONUS = 10.0        # base bonus for reaching the goal
    SPEED_BONUS = 10.0       # extra bonus scaled by fraction of steps left
    COLLISION_PENALTY = 1.0  # penalty for bumping into a wall or border
    STEP_COST = 0.1          # small cost per step to favor short paths

    goal = next_state["goal_pos"]
    walls = next_state["walls"]
    grid_size = next_state["grid_size"]
    max_steps = next_state["max_steps"]

    # 1. Progress toward the goal along the shortest free path.
    #    Positive if the agent got closer, negative if it moved farther away.
    d_prev = _distance(state["agent_pos"], goal, walls, grid_size)
    d_next = _distance(next_state["agent_pos"], goal, walls, grid_size)
    reward = PROGRESS_WEIGHT * (d_prev - d_next)

    # 2. Penalty for collisions. The agent did not move, so progress is 0 here.
    #    The penalty discourages repeatedly walking into walls.
    if info.get("collision", False):
        reward -= COLLISION_PENALTY

    # 3. Goal bonus. Faster arrival earns more, since the bonus is scaled
    #    by the fraction of the episode budget still unused.
    if info.get("reached_goal", False):
        steps_taken = next_state["step"]          # steps including this one
        steps_left = max(max_steps - steps_taken, 0)
        time_fraction = steps_left / max_steps if max_steps > 0 else 0.0
        reward += GOAL_BONUS + SPEED_BONUS * time_fraction

    # 4. Step cost, so longer episodes are worse.
    reward -= STEP_COST

    reward = float(reward)
    if not math.isfinite(reward):
        return 0.0
    return reward
```