"""Tests de l'environnement et des récompenses de référence."""

import copy
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from text2reward.environment.gridworld import FREE_CELLS, GRID_SIZE, MOVES, SPLITS, WALLS, GridWorldEnv
from text2reward.generation.sandbox import load_reward
from text2reward.reward.baselines import dense_manual_reward, path_lengths, sparse_reward
from text2reward.variation.property_tests import test_properties as check_properties

GENERATED = Path(__file__).resolve().parents[1] / "results" / "generated"
UP, RIGHT, DOWN, LEFT = range(4)


def make_env(reward_fn=sparse_reward, **kwargs):
    return GridWorldEnv(reward_fn, **kwargs)


def shortest_path_action(agent, goal):
    lengths = path_lengths(goal, WALLS, GRID_SIZE)
    return min(MOVES, key=lambda a: lengths.get((agent[0] + MOVES[a][0], agent[1] + MOVES[a][1]), 10**6))


def test_gymnasium_contract():
    check_env(make_env(dense_manual_reward), skip_render_check=True)


def test_stable_baselines3_contract():
    checker = pytest.importorskip("stable_baselines3.common.env_checker")
    checker.check_env(make_env(dense_manual_reward))


def test_split_is_a_partition():
    train, test = set(SPLITS["train"]), set(SPLITS["test"])
    n_pairs = len(FREE_CELLS) * (len(FREE_CELLS) - 1)
    assert not train & test
    assert len(train) + len(test) == len(SPLITS["train"]) + len(SPLITS["test"]) == n_pairs
    assert len(train) == int(0.8 * n_pairs)


@pytest.mark.parametrize("split", ["train", "test"])
def test_reset_draws_from_its_split(split):
    env = make_env(split=split)
    env.reset(seed=0)
    for _ in range(300):
        env.reset()
        assert (env._agent, env._goal) in SPLITS[split]


def test_same_seed_gives_same_episodes():
    first, second = make_env(), make_env()
    a = [first.reset(seed=3)[0]] + [first.reset()[0] for _ in range(20)]
    b = [second.reset(seed=3)[0]] + [second.reset()[0] for _ in range(20)]
    assert np.array_equal(a, b)


def test_moves_and_observation():
    env = make_env()
    obs, info = env.reset(options={"pair": ((1, 1), (6, 6))})
    assert np.allclose(obs, np.array([1, 1, 6, 6]) / 6) and obs.dtype == np.float32
    assert info["is_success"] is False and info["episode_collisions"] == 0
    for action, cell in ((UP, (0, 1)), (RIGHT, (0, 2)), (DOWN, (1, 2)), (LEFT, (1, 1))):
        obs, *_, info = env.step(action)
        assert np.allclose(obs[:2] * 6, cell) and not info["collision"]


@pytest.mark.parametrize("start, action", [((0, 0), UP), ((0, 2), RIGHT)])
def test_collision_with_border_or_wall_keeps_agent_in_place(start, action):
    env = make_env()
    before, _ = env.reset(options={"pair": (start, (6, 6))})
    for count in (1, 2):
        after, _, terminated, truncated, info = env.step(action)
        assert np.array_equal(before, after)
        assert info["collision"] and info["episode_collisions"] == count
        assert not terminated and not truncated


def test_success_terminates():
    env = make_env()
    env.reset(options={"pair": ((0, 0), (0, 1))})
    _, reward, terminated, truncated, info = env.step(RIGHT)
    assert reward == 1.0 and terminated and not truncated and info["is_success"]


def test_truncation_after_max_steps():
    env = make_env()
    env.reset(options={"pair": ((0, 0), (6, 6))})
    ends = [env.step(UP)[2:4] for _ in range(40)]
    assert ends[:-1] == [(False, False)] * 39 and ends[-1] == (False, True)


def test_reaching_goal_on_last_step_is_a_success():
    env = make_env(max_steps=1)
    env.reset(options={"pair": ((0, 0), (0, 1))})
    assert env.step(RIGHT)[2:4] == (True, False)


def test_reward_receives_the_documented_transition():
    calls = []

    def spy(state, action, next_state, info):
        calls.append(copy.deepcopy((state, action, next_state, info)))
        return 0.0

    env = make_env(spy)
    env.reset(options={"pair": ((0, 0), (6, 6))})
    env.step(np.int64(DOWN))
    state, action, next_state, info = calls[0]
    assert state == {"agent_pos": (0, 0), "goal_pos": (6, 6), "walls": WALLS,
                     "grid_size": 7, "step": 0, "max_steps": 40}
    assert next_state == {**state, "agent_pos": (1, 0), "step": 1}
    assert type(action) is int and info["collision"] is False and info["reached_goal"] is False


@pytest.mark.parametrize("kwargs, error", [
    ({"reward_fn": None}, TypeError),
    ({"reward_fn": sparse_reward, "split": "validation"}, ValueError),
    ({"reward_fn": sparse_reward, "max_steps": 0}, ValueError),
])
def test_invalid_arguments(kwargs, error):
    with pytest.raises(error):
        GridWorldEnv(**kwargs)


@pytest.mark.parametrize("pair", [((0, 0), (0, 0)), ((0, 3), (0, 0)), ((0, 0), (7, 0))])
def test_invalid_pair(pair):
    with pytest.raises(ValueError):
        make_env().reset(options={"pair": pair})


def test_every_pair_is_solvable_by_the_shortest_path():
    env = make_env(dense_manual_reward)
    for start, goal in SPLITS["train"] + SPLITS["test"]:
        env.reset(options={"pair": (start, goal)})
        length = path_lengths(goal, WALLS, GRID_SIZE)[start]
        agent = start
        for k in range(length):
            action = shortest_path_action(agent, goal)
            agent = (agent[0] + MOVES[action][0], agent[1] + MOVES[action][1])
            _, reward, terminated, truncated, info = env.step(action)
            assert reward > 0 and not truncated and not info["collision"]
            assert terminated == (k == length - 1)


def test_sparse_reward_only_at_goal():
    env = make_env(sparse_reward)
    env.reset(options={"pair": ((0, 0), (0, 2))})
    assert [env.step(a)[1] for a in (UP, RIGHT, RIGHT)] == [0.0, 0.0, 1.0]


def test_dense_reward_values():
    env = make_env(dense_manual_reward)
    env.reset(options={"pair": ((0, 1), (0, 2))})
    # s'éloigner, collision, se rapprocher, arriver
    assert [env.step(a)[1] for a in (LEFT, UP, RIGHT, RIGHT)] == pytest.approx([-1.1, -1.1, 0.9, 10.9])


def test_dense_reward_accepts_the_detour_through_the_door():
    env = make_env(dense_manual_reward)
    env.reset(options={"pair": ((2, 2), (4, 2))})  # la porte est à gauche, en (3, 1)
    assert env.step(LEFT)[1] > 0


def test_dense_reward_satisfies_the_properties():
    results = check_properties(dense_manual_reward, walls=WALLS)
    assert all(r["checked"] and not r["violations"] for r in results.values())


@pytest.mark.parametrize("run", sorted(p.parent.name for p in GENERATED.glob("*/reward.py")))
def test_generated_rewards_work_on_this_grid(run):
    """Les récompenses ont été testées sur une autre disposition de murs (sandbox.py)."""
    reward_fn = load_reward(GENERATED / run)
    assert all(not r["violations"] for r in check_properties(reward_fn, walls=WALLS).values())
    env = make_env(reward_fn)
    env.reset(seed=0)
    env.action_space.seed(0)
    for _ in range(300):
        _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        assert np.isfinite(reward)
        if terminated or truncated:
            env.reset()
