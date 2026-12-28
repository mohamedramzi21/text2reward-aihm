"""Navigation dans un entrepôt. Coordonnées (ligne, colonne), origine en haut à gauche."""

import heapq
import json
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import product
from pathlib import Path

import gymnasium as gym
import numpy as np

from text2reward.environment.gridworld import MOVES
from text2reward.generation.sandbox import load_reward_from_source
from text2reward.reward.baselines import path_lengths


ROOT = Path(__file__).resolve().parent
MISSIONS = json.loads((ROOT / "consignes.json").read_text(encoding="utf-8"))
WIDTH, HEIGHT = 15, 9
LANE = 4
LIMIT = 40
DOCKS = ((1, 13), (13, 1), (0, 14), (14, 0))


@dataclass(frozen=True)
class Warehouse:
    # Colonnes des passages à travers les deux rangées de rayonnages.
    top_left: int
    top_right: int
    bottom_left: int
    bottom_right: int
    rough_center: int

    @cached_property
    def racks(self):
        boxes = set()
        for row, left, right in ((2, self.top_left, self.top_right),
                                 (5, self.bottom_left, self.bottom_right)):
            for col in range(1, WIDTH - 1):
                if col not in (left, right):
                    boxes.update(((row, col), (row + 1, col)))
        for row in (0, HEIGHT - 1):
            boxes.update((row, col) for col in range(1, WIDTH - 1) if col not in (4, 5, 9, 10))
        return frozenset(boxes)

    @cached_property
    def rough(self):
        return frozenset((LANE, self.rough_center + shift) for shift in (-1, 0, 1))

    @cached_property
    def walls(self):
        # La fonction de distance du projet initial travaille sur une grille carrée.
        return self.racks | frozenset((HEIGHT, col) for col in range(WIDTH))

    def distances(self, goal, avoid_rough=False):
        obstacles = self.walls | self.rough if avoid_rough else self.walls
        return path_lengths(goal, obstacles, WIDTH)

    @lru_cache(maxsize=None)
    def smooth_costs(self, goal):
        """Dijkstra en sens inverse. Le surcoût s'applique à la case d'arrivée."""
        costs = {goal: 0}
        queue = [(0, goal)]
        while queue:
            cost, current = heapq.heappop(queue)
            if cost > costs[current]:
                continue
            incoming = cost + 1 + 4 * (current in self.rough)
            for action in MOVES:
                previous = self.move(current, action)
                if incoming < costs.get(previous, float("inf")):
                    costs[previous] = incoming
                    heapq.heappush(queue, (incoming, previous))
        return costs

    def move(self, cell, action):
        dr, dc = MOVES[action]
        row, col = cell[0] + dr, cell[1] + dc
        if not (0 <= row < HEIGHT and 0 <= col < WIDTH) or (row, col) in self.racks:
            return cell
        return row, col

    @cached_property
    def sensors(self):
        """Portée des quatre rayons de visibilité et obstacles immédiats."""
        readings = {}
        for pos in product(range(HEIGHT), range(WIDTH)):
            if pos in self.racks:
                continue
            features = []
            for action in MOVES:
                first = self.move(pos, action)
                end = pos
                span = 0
                while (following := self.move(end, action)) != end:
                    span += 1
                    end = following
                features.extend((first == pos, first in self.rough, span / (WIDTH - 1)))
            readings[pos] = features
        return readings


# Les plans pilotes servent au diagnostic. Le test final utilise six autres plans.
PILOT_PLANS = (
    Warehouse(3, 11, 4, 10, 7),
    Warehouse(4, 10, 2, 12, 6),
    Warehouse(2, 12, 3, 11, 8),
    Warehouse(4, 12, 2, 10, 7),
    Warehouse(2, 10, 4, 11, 6),
    Warehouse(3, 10, 4, 12, 8),
)
TEST_PLANS = (
    Warehouse(4, 10, 3, 11, 7),
    Warehouse(2, 11, 4, 12, 6),
    Warehouse(4, 12, 2, 10, 8),
    Warehouse(2, 10, 3, 12, 7),
    Warehouse(3, 12, 4, 10, 6),
    Warehouse(3, 11, 2, 12, 8),
)
TRAIN_PLANS = tuple(
    plan for plan in (
        Warehouse(*params) for params in product((2, 3, 4), (10, 11, 12), (2, 3, 4),
                                                 (10, 11, 12), (6, 7, 8))
    ) if plan not in TEST_PLANS + PILOT_PLANS
)


@lru_cache
def reward_source(mission):
    if mission not in MISSIONS:
        raise ValueError(f"Consigne inconnue : {mission}")
    return (ROOT / "recompenses" / f"{mission}.py").read_text(encoding="utf-8")


class WarehouseEnv(gym.Env):
    def __init__(self, mission, plans=TRAIN_PLANS):
        super().__init__()
        self.plans = plans
        self.reward_fn = load_reward_from_source(reward_source(mission))
        self.action_space = gym.spaces.Discrete(len(MOVES))
        self.observation_space = gym.spaces.Box(-1, 1, shape=(21,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if not options:
            self.plan = self.plans[self.np_random.integers(len(self.plans))]
            start, end = DOCKS[self.np_random.integers(len(DOCKS))]
        else:
            self.plan = self.plans[options["plan"]]
            start, end = DOCKS[options["docks"]]
        self.pos = (LANE, start)
        self.goal = (LANE, end)
        self.distances = self.plan.distances(self.goal)
        self.costs = self.plan.smooth_costs(self.goal)
        self.steps = self.collisions = self.exposure = 0
        return self._observation(), {}

    def _observation(self):
        row, col = self.pos
        dy, dx = self.goal[0] - row, self.goal[1] - col
        center = self.plan.rough_center
        # Aucune distance calculée par le planificateur dans l'observation.
        values = [dx / (WIDTH - 1), dy / LANE, dx > 0, dx < 0, dy > 0, dy < 0,
                  (center - col) / (WIDTH - 1), col < center - 1, col > center + 1]
        return np.asarray(values + self.plan.sensors[self.pos], dtype=np.float32)

    def _state(self):
        return {"agent_pos": self.pos, "goal_pos": self.goal, "step": self.steps,
                "distance": self.distances[self.pos], "smooth_cost": self.costs[self.pos]}

    def step(self, action):
        before = self._state()
        self.pos = self.plan.move(self.pos, int(action))
        self.steps += 1
        collision = before["agent_pos"] == self.pos
        on_rough = self.pos in self.plan.rough
        self.collisions += int(collision)
        self.exposure += int(on_rough)
        delivered = self.pos == self.goal
        info = {"collision": collision, "on_rough": on_rough, "reached_goal": delivered,
                "is_success": delivered, "episode_collisions": self.collisions,
                "rough_steps": self.exposure}
        reward = self.reward_fn(before, int(action), self._state(), info)
        return self._observation(), float(reward), delivered, self.steps >= LIMIT and not delivered, info
