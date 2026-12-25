## 1. What the task means

The task has two requirements:

- **Reach the goal as quickly as possible.** The agent should take the shortest feasible path, so each step should cost a little, and getting closer to the goal should be rewarded.
- **Don't bump into walls.** A move into a wall or the border leaves the agent in place, wasting a step. This should be penalized explicitly, because a collision produces no progress and would otherwise only be discouraged indirectly by the step cost.

From this, the reward needs four parts:

1. **Progress toward the goal.** Measure the distance before and after the move. I use the shortest-path (BFS) distance around walls rather than Manhattan distance, because Manhattan distance can reward moving toward a goal that sits behind a wall. The change in distance is a potential-based shaping term, so it guides the agent without changing which policy is optimal.
2. **Goal bonus.** A large positive reward on arrival. It is scaled up for earlier arrival, so faster solutions score higher.
3. **Collision penalty.** A negative reward when `info["collision"]` is True.
4. **Step cost.** A small constant negative reward per step to favor short paths.

The timeout at `max_steps` needs no special term, because the step cost already makes long episodes less rewarding.

## 2. Reward function

```python
import math


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    # ---- Hyperparameters (constants, not global state) ----
    PROGRESS_SCALE = 1.0      # reward per cell of shortest-path progress
    COLLISION_PENALTY = -1.0  # extra penalty for hitting a wall or border
    STEP_COST = -0.05         # small per-step cost to favor short paths
    GOAL_BASE = 10.0          # base bonus for reaching the goal
    GOAL_TIME_BONUS = 5.0     # extra bonus scaled by unused steps

    grid_size = state["grid_size"]
    walls = state["walls"]

    def shortest_distance(start, goal):
        """BFS shortest-path length around walls. Falls back to Manhattan distance
        if the goal is unreachable. Uses only plain Python (no collections import)."""
        if start == goal:
            return 0.0
        frontier = [start]          # list used as a FIFO queue
        dist = {start: 0}
        head = 0
        while head < len(frontier):
            r, c = frontier[head]
            head += 1
            for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
                nb = (r + dr, c + dc)
                nr, nc = nb
                if (0 <= nr < grid_size and 0 <= nc < grid_size
                        and nb not in walls and nb not in dist):
                    dist[nb] = dist[(r, c)] + 1
                    if nb == goal:
                        return float(dist[nb])
                    frontier.append(nb)
        # Goal unreachable from start (should not happen in a valid map): fallback
        return float(abs(start[0] - goal[0]) + abs(start[1] - goal[1]))

    agent_before = tuple(state["agent_pos"])
    agent_after = tuple(next_state["agent_pos"])
    goal = tuple(next_state["goal_pos"])

    # ---- 1. Progress toward goal ----
    # After a collision the agent does not move, so progress is automatically 0.
    d_before = shortest_distance(agent_before, goal)
    d_after = shortest_distance(agent_after, goal)
    progress = PROGRESS_SCALE * (d_before - d_after)  # in {-1, 0, +1} per step

    reward = progress

    # ---- 2. Step cost ----
    reward += STEP_COST

    # ---- 3. Collision penalty ----
    if info.get("collision", False):
        reward += COLLISION_PENALTY

    # ---- 4. Goal bonus (larger if reached earlier) ----
    if info.get("reached_goal", False):
        max_steps = next_state["max_steps"]
        steps_used = next_state["step"]  # steps taken after this transition
        remaining = max(0, max_steps - steps_used)
        time_fraction = remaining / max_steps if max_steps > 0 else 0.0
        reward += GOAL_BASE + GOAL_TIME_BONUS * time_fraction

    if not math.isfinite(reward):
        return 0.0
    return float(reward)
```