"""Environnement de navigation : une grille 7 x 7 divisée en quatre pièces.

Contrat complet : docs/interfaces.md. La récompense est fournie par l'extérieur (reward_fn) : les
conditions A, B et C utilisent exactement le même environnement, seule la récompense change.

Usage :
    python -m text2reward.environment.gridworld      affiche la grille et les tailles du split
"""

import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# '#' = mur, '.' = case libre. Quatre pièces reliées par quatre portes : pour changer de pièce, il faut
# passer par une porte, ce qui impose un détour dans 296 des 1560 paires (départ, cible), soit 19 %.
LAYOUT = (
    "...#...",
    ".......",
    "...#...",
    "#.###.#",
    "...#...",
    ".......",
    "...#...",
)
GRID_SIZE = len(LAYOUT)
WALLS = frozenset((r, c) for r, row in enumerate(LAYOUT) for c, char in enumerate(row) if char == "#")
FREE_CELLS = tuple((r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE) if (r, c) not in WALLS)

MOVES = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}  # haut, droite, bas, gauche
DEFAULT_MAX_STEPS = 40
SPLIT_SEED = 0
TRAIN_FRACTION = 0.8


def _build_splits() -> dict:
    """Découpe une fois pour toutes les paires (départ, cible) : 80 % train, 20 % test."""
    pairs = [(start, goal) for start in FREE_CELLS for goal in FREE_CELLS if start != goal]
    random.Random(SPLIT_SEED).shuffle(pairs)
    n_train = int(TRAIN_FRACTION * len(pairs))
    return {"train": tuple(pairs[:n_train]), "test": tuple(pairs[n_train:])}


SPLITS = _build_splits()


class GridWorldEnv(gym.Env):
    """L'agent doit atteindre la cible en max_steps pas au plus.

    reward_fn(state, action, next_state, info) -> float est appelée une fois par pas.
    reset(options={"pair": (depart, cible)}) impose une paire, par exemple pour évaluer toutes
    les paires de SPLITS["test"]. Sans option, la paire est tirée au hasard dans le split.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(self, reward_fn, split: str = "train", max_steps: int = DEFAULT_MAX_STEPS,
                 render_mode: str | None = None):
        if not callable(reward_fn):
            raise TypeError("reward_fn doit être une fonction (state, action, next_state, info) -> float")
        if split not in SPLITS:
            raise ValueError(f"split inconnu : {split!r} (attendu : 'train' ou 'test')")
        if max_steps < 1:
            raise ValueError("max_steps doit être au moins 1")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode inconnu : {render_mode!r}")
        self.reward_fn = reward_fn
        self.split = split
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(len(MOVES))
        self.observation_space = spaces.Box(0.0, 1.0, shape=(4,), dtype=np.float32)
        self._agent = None
        self._goal = None
        self._steps = 0
        self._collisions = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "pair" in options:
            start, goal = (tuple(int(x) for x in cell) for cell in options["pair"])
            if start == goal or start not in FREE_CELLS or goal not in FREE_CELLS:
                raise ValueError(f"paire invalide : départ {start}, cible {goal}")
        else:
            pairs = SPLITS[self.split]
            start, goal = pairs[int(self.np_random.integers(len(pairs)))]
        self._agent, self._goal = start, goal
        self._steps = 0
        self._collisions = 0
        return self._observation(), self._info(collision=False)

    def step(self, action):
        if self._agent is None:
            raise RuntimeError("appeler reset() avant step()")
        action = int(action)
        if action not in MOVES:
            raise ValueError(f"action invalide : {action}")

        state = self._state()
        row, col = self._agent[0] + MOVES[action][0], self._agent[1] + MOVES[action][1]
        collision = not (0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE) or (row, col) in WALLS
        if not collision:
            self._agent = (row, col)
        self._steps += 1
        self._collisions += int(collision)

        info = self._info(collision)
        reward = float(self.reward_fn(state, action, self._state(), dict(info)))
        terminated = info["reached_goal"]
        truncated = not terminated and self._steps >= self.max_steps
        return self._observation(), reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "ansi" or self._agent is None:
            return None
        grid = [list(row) for row in LAYOUT]
        grid[self._goal[0]][self._goal[1]] = "G"
        grid[self._agent[0]][self._agent[1]] = "A"
        return "\n".join(" ".join(row) for row in grid)

    def _state(self) -> dict:
        return {
            "agent_pos": self._agent,
            "goal_pos": self._goal,
            "walls": WALLS,
            "grid_size": GRID_SIZE,
            "step": self._steps,
            "max_steps": self.max_steps,
        }

    def _info(self, collision: bool) -> dict:
        reached = self._agent == self._goal
        return {
            "collision": collision,
            "reached_goal": reached,
            "is_success": reached,
            "episode_collisions": self._collisions,
        }

    def _observation(self) -> np.ndarray:
        return np.array([*self._agent, *self._goal], dtype=np.float32) / (GRID_SIZE - 1)


if __name__ == "__main__":
    print("\n".join(" ".join(row) for row in LAYOUT))
    print(f"\ncases libres : {len(FREE_CELLS)} | murs : {len(WALLS)}")
    print(f"paires (départ, cible) : {len(SPLITS['train'])} train, {len(SPLITS['test'])} test")
