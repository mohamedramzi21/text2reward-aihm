"""Tests de la génération pour l'entrepôt, avec un faux LLM : aucun appel à l'API."""

import json

import pytest

from text2reward.entrepot.comportement import _warehouse, behaviour
from text2reward.entrepot.contrat import (
    CONFIGS,
    WAREHOUSE_DIR,
    build_warehouse_prompt,
    validate_warehouse,
    warehouse_transitions,
)
from text2reward.entrepot.generer import generate_warehouse
from text2reward.entrepot.retour_humain import improve
from text2reward.generation.sandbox import load_reward

REWARDS = {f.stem: f for f in (WAREHOUSE_DIR / "recompenses").glob("*.py")}
CRASH = "def compute_reward(state, action, next_state, info):\n    return float(state['velocity'])\n"


class FakeLLM:
    def __init__(self, *codes):
        self.codes = list(codes)
        self.prompts = []

    def __call__(self, prompt, model, max_tokens, temperature):
        self.prompts.append(prompt if isinstance(prompt, str) else prompt[-1]["content"])
        return f"```python\n{self.codes.pop(0)}```", {"stop_reason": "end_turn", "input_tokens": 1, "output_tokens": 1}


def test_transitions_match_the_environment():
    env = _warehouse()
    plan, goal = env.PILOT_PLANS[0], (4, 13)
    distances, costs = plan.distances(goal), plan.smooth_costs(goal)
    for state, action, next_state, info in warehouse_transitions().values():
        assert plan.move(state["agent_pos"], action) == next_state["agent_pos"]
        for s in (state, next_state):
            assert (s["distance"], s["smooth_cost"]) == (distances[s["agent_pos"]], costs[s["agent_pos"]])
        assert info["on_rough"] == (next_state["agent_pos"] in plan.rough)


def test_transition_keys_match_the_environment():
    env = _warehouse().WarehouseEnv("express", _warehouse().PILOT_PLANS)
    env.reset(seed=0)
    state, _, _, info = warehouse_transitions()["move_closer"]
    assert set(state) == set(env._state()) and set(info) == set(env.step(1)[4])


@pytest.mark.parametrize("config", CONFIGS)
def test_prompt(config):
    prompt = build_warehouse_prompt(config)
    assert ("smooth_cost" in prompt) == CONFIGS[config]["smooth_cost"]
    assert "{" not in prompt.replace("{0, 1, 2, 3}", "")


def test_generation_saves_everything_and_repairs(tmp_path):
    llm = FakeLLM(CRASH, REWARDS["express"].read_text(encoding="utf-8"))
    summary = generate_warehouse("express", "run", llm=llm, results_dir=tmp_path)
    run = tmp_path / "express" / "run"
    assert not summary["initial_ok"] and summary["final_ok"] and summary["n_corrections"] == 1
    assert "KeyError" in llm.prompts[1]
    assert {"prompt.txt", "response.md", "meta.json", "reward.py", "repair"} <= {p.name for p in run.iterdir()}
    assert validate_warehouse((run / "reward.py").read_text(encoding="utf-8"))["ok"]


def test_human_feedback_creates_successive_iterations(tmp_path):
    code = REWARDS["premier_essai"].read_text(encoding="utf-8")
    generate_warehouse("fragile", "run", llm=FakeLLM(code), results_dir=tmp_path)
    run = tmp_path / "fragile" / "run"
    llm = FakeLLM(code, code)
    first, _ = improve(run, "Le robot hésite.", "Il doit avancer.", llm=llm)
    second, _ = improve(first, "Il hésite encore.", "Il doit avancer.", llm=llm)
    assert (first.name, second.name) == ("run_iter1", "run_iter2")
    assert "Le robot hésite." in llm.prompts[0] and code.strip() in llm.prompts[0]
    assert json.loads((second / "meta.json").read_text(encoding="utf-8"))["previous_run"] == "run_iter1"
    with pytest.raises(ValueError):
        improve(run, " ", "conseil", llm=llm)


def test_encouraged_behaviour_of_existing_rewards():
    express, fragile = (behaviour(load_reward(REWARDS[name])) for name in ("express", "fragile"))
    assert express["plus_courts"] == express["trajets"] and express["sans_secousse"] == 0
    assert fragile["sans_secousse"] == fragile["trajets"]
