def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    # Weights
    GOAL_BONUS = 10.0        # reaching the goal
    PROGRESS_W = 0.5         # per unit of shortest-path distance gained
    STEP_COST = 0.05         # small per-step cost -> short paths
    COLLISION_PENALTY = 0.5  # extra penalty for bumping into wall/border

    size = int(state["grid_size"])
    walls = state["walls"]
    goal = tuple(state["goal_pos"])

    # BFS from the goal over free cells: true walking distance, wall-aware.
    dist = {goal: 0}
    queue = [goal]
    head = 0
    while head < len(queue):
        r, c = queue[head]
        head += 1
        d = dist[(r, c)]
        for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size:
                nxt = (nr, nc)
                if nxt not in walls and nxt not in dist:
                    dist[nxt] = d + 1
                    queue.append(nxt)

    def path_dist(pos):
        pos = tuple(pos)
        if pos in dist:
            return float(dist[pos])
        # Fallback (unreachable cell): Manhattan distance
        return float(abs(pos[0] - goal[0]) + abs(pos[1] - goal[1]))

    d_before = path_dist(state["agent_pos"])
    d_after = path_dist(next_state["agent_pos"])

    # Progress shaping: positive when getting closer, negative when moving away.
    # A collision gives zero progress, so it only incurs step cost + penalty.
    reward = PROGRESS_W * (d_before - d_after)

    # Per-step cost
    reward -= STEP_COST

    # Penalty for undesired event: collision
    if info.get("collision", False):
        reward -= COLLISION_PENALTY

    # Goal bonus
    if info.get("reached_goal", False):
        reward += GOAL_BONUS

    return float(reward)
