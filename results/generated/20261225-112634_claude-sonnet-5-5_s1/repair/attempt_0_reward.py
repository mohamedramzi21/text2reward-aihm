def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    # Shortest-path distance (BFS from goal, respecting walls) as the potential.
    walls = set(tuple(w) for w in state["walls"])
    n = int(state["grid_size"])
    goal = (int(state["goal_pos"][0]), int(state["goal_pos"][1]))

    # BFS from the goal over free cells
    dist_map = {goal: 0}
    queue = [goal]
    head = 0
    while head < len(queue):
        r, c = queue[head]
        head += 1
        d = dist_map[(r, c)]
        for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and (nr, nc) not in walls and (nr, nc) not in dist_map:
                dist_map[(nr, nc)] = d + 1
                queue.append((nr, nc))

    def dist(pos):
        p = (int(pos[0]), int(pos[1]))
        if p in dist_map:
            return float(dist_map[p])
        # Fallback if unreachable: Manhattan distance (keeps the value finite)
        return float(abs(p[0] - goal[0]) + abs(p[1] - goal[1]))

    # 1. Progress: positive when getting closer by true path length, negative when moving away
    progress = dist(state["agent_pos"]) - dist(next_state["agent_pos"])

    reward = 1.0 * progress

    # 2. Goal bonus
    if info.get("reached_goal", False):
        reward += 10.0

    # 3. Penalty for bumping into a wall / border
    if info.get("collision", False):
        reward -= 0.5

    # 4. Small step cost to encourage short paths
    reward -= 0.05

    return float(reward)
