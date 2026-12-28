"""Tests de l'entraînement et de l'évaluation : politiques écrites à la main, aucun apprentissage long."""

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from text2reward.entrepot.comportement import _warehouse, behaviour
from text2reward.entrepot.expert import express_reward, fragile_reward
from text2reward.environment.gridworld import GRID_SIZE, MOVES, SPLITS, WALLS, GridWorldEnv
from text2reward.reward.baselines import dense_manual_reward, path_lengths
from text2reward.training import entrepot, grille
from text2reward.training.commun import CONFIG, train


class GridExpert:
    """Politique optimale de la grille, avec la même interface qu'un modèle PPO."""

    def predict(self, observations, deterministic):
        assert deterministic
        actions = []
        for *agent, goal_row, goal_col in np.rint(observations * (GRID_SIZE - 1)).astype(int).tolist():
            lengths = path_lengths((goal_row, goal_col), WALLS, GRID_SIZE)
            actions.append(min(MOVES, key=lambda a: lengths.get(
                (agent[0] + MOVES[a][0], agent[1] + MOVES[a][1]), 10**6)))
        return np.array(actions), None


class Constant:
    def __init__(self, action):
        self.action = action

    def predict(self, observations, deterministic):
        return np.full(len(observations), self.action), None


def test_grid_evaluation_of_an_optimal_policy():
    episodes = grille.run_episodes(GridExpert(), "test")
    summary = grille.summarize(episodes)
    assert len(episodes) == len(SPLITS["test"]) == 312
    assert summary["success_rate"] == 1.0 and summary["collisions"] == 0.0
    assert all(e["steps"] == path_lengths(e["goal"], WALLS, GRID_SIZE)[e["start"]] for e in episodes)


def test_grid_evaluation_counts_failures():
    summary = grille.summarize(grille.run_episodes(Constant(0), "test"))
    assert 0 < summary["success_rate"] < 0.2 and summary["collisions"] > 0


def test_warehouse_evaluation():
    """Avancer tout droit à droite : 12 des 24 livraisons, par le sol irrégulier."""
    express = entrepot.summarize(entrepot.run_episodes(Constant(1), "express"))
    fragile = entrepot.summarize(entrepot.run_episodes(Constant(1), "fragile"))
    assert (express["success_rate"], express["delivery_rate"]) == (0.5, 0.5)
    assert (fragile["success_rate"], fragile["delivery_rate"]) == (0.0, 0.5)


def test_warehouse_expert_rewards_encode_the_instructions():
    express, fragile = behaviour(express_reward), behaviour(fragile_reward)
    assert express["plus_courts"] == fragile["sans_secousse"] == express["trajets"]


def test_every_condition_uses_the_same_settings():
    assert CONFIG["seeds"] == [0, 1, 2, 3, 4]
    rewards = entrepot.available_rewards()
    assert len(rewards) == 12 and set(grille.CONDITIONS) == {"A", "B", "C"}
    assert set(entrepot.make_env("express", express_reward, _warehouse().TEST_PLANS).plans) \
        .isdisjoint(_warehouse().TRAIN_PLANS)


def test_short_training_records_a_curve():
    rollout = CONFIG["n_envs"] * CONFIG["ppo"]["n_steps"]
    model, curve, cpu_seconds = train(lambda: GridWorldEnv(dense_manual_reward), 0, 2 * rollout, rollout,
                                      lambda trained: {"value": 1})
    assert [row["steps"] for row in curve] == [0, rollout, 2 * rollout]
    assert model.num_timesteps == 2 * rollout and cpu_seconds > 0
