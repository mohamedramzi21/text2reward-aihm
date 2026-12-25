"""Tests de la partie LLM avec un faux LLM : aucun appel à l'API, aucune clé nécessaire."""

import json

import pytest

from text2reward.generation.generate import extract_reward_code
from text2reward.generation.repair import repair_run
from text2reward.generation.sandbox import check_source, validate_source
from text2reward.run_llm import process_runs
from text2reward.variation.property_tests import validate_properties
from text2reward.variation.refine import refine_run

HEADER = "def compute_reward(state, action, next_state, info):\n"
GOOD = HEADER + """    def distance(s):
        return sum(abs(a - g) for a, g in zip(s["agent_pos"], s["goal_pos"]))
    reward = 0.5 * (distance(state) - distance(next_state)) - 0.05
    if info["reached_goal"]:
        reward += 10.0
    if info["collision"]:
        reward -= 1.0
    return float(reward)
"""
SPARSE = HEADER + "    return 1.0 if info['reached_goal'] else 0.0\n"
BAD_COLLISION = GOOD.replace("reward -= 1.0", "reward += 1.0")
CRASH = HEADER + "    return float(state['velocity'])\n"
NAN = HEADER + "    return float('nan')\n"


def answer(code):
    return f"Reasoning.\n```python\n{code}```"


class FakeLLM:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.conversations = []

    def __call__(self, messages, model, max_tokens, temperature):
        self.conversations.append([dict(message) for message in messages])
        return self.answers.pop(0), {"stop_reason": "end_turn", "input_tokens": 10, "output_tokens": 5}


def make_run(folder, code):
    folder.mkdir(parents=True)
    (folder / "prompt.txt").write_text("prompt", encoding="utf-8")
    (folder / "response.md").write_text(answer(code) if code else "no code", encoding="utf-8")
    if code:
        (folder / "reward.py").write_text(code, encoding="utf-8")
    meta = {"model": "fake", "max_tokens": 100, "temperature": None, "stop_reason": "end_turn"}
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


def reward_of(folder):
    return (folder / "reward.py").read_text(encoding="utf-8")


def test_extraction_keeps_last_complete_function():
    assert "velocity" not in extract_reward_code(answer(CRASH) + answer(GOOD))
    with pytest.raises(ValueError):
        extract_reward_code("```python\nx = 1\n```")


@pytest.mark.parametrize("code", [
    "import os\n" + GOOD,
    GOOD.replace("return float(reward)", "return eval('1')"),
    "def other():\n    return 0\n",
    "def compute_reward(state):\n    return 0.0\n",
    "def compute_reward(:\n",
])
def test_static_check_rejects(code):
    assert check_source(code)


def test_sandbox_reports_runtime_errors_and_timeout():
    assert validate_source(GOOD)["ok"]
    assert "KeyError" in validate_source(CRASH)["errors"][0]
    assert "non-finite" in validate_source(NAN)["errors"][0]
    report = validate_source(HEADER + "    while True:\n        pass\n", timeout_s=4)
    assert "Timeout" in report["errors"][0]


def test_repair_makes_no_call_when_code_runs(tmp_path):
    run = make_run(tmp_path / "run", GOOD)
    llm = FakeLLM()
    summary = repair_run(run, llm=llm)
    assert summary["initial_ok"] and summary["n_corrections"] == 0 and not llm.conversations


def test_repair_sends_error_and_keeps_history(tmp_path):
    run = make_run(tmp_path / "run", CRASH)
    llm = FakeLLM(answer(NAN), answer(GOOD))
    summary = repair_run(run, llm=llm)
    assert (summary["initial_ok"], summary["final_ok"], summary["n_corrections"]) == (False, True, 2)
    assert "KeyError" in llm.conversations[0][-1]["content"]
    assert [m["role"] for m in llm.conversations[1]] == ["user", "assistant", "user", "assistant", "user"]
    assert reward_of(run).strip() == GOOD.strip()
    assert (run / "repair" / "attempt_0_reward.py").read_text(encoding="utf-8") == CRASH
    assert repair_run(run, llm=FakeLLM()) == summary  # déjà fait : pas de nouvel appel


def test_repair_stops_after_max_attempts(tmp_path):
    run = make_run(tmp_path / "run", CRASH)
    llm = FakeLLM(answer(CRASH), "no code", answer(CRASH), answer(GOOD))
    summary = repair_run(run, max_attempts=3, llm=llm)
    assert not summary["final_ok"] and summary["n_corrections"] == 3
    with pytest.raises(ValueError):
        refine_run(run, llm=llm)


def test_repair_when_first_answer_has_no_code(tmp_path):
    run = make_run(tmp_path / "run", None)
    assert repair_run(run, llm=FakeLLM(answer(GOOD)))["final_ok"]
    assert reward_of(run).strip() == GOOD.strip()


@pytest.mark.parametrize("code, broken", [
    (GOOD, set()),
    (SPARSE, {"progress", "collision"}),
    (BAD_COLLISION, {"collision"}),
])
def test_properties(code, broken):
    report = validate_properties(code)
    assert report["execution_ok"]
    assert {name for name, r in report["properties"].items() if r["violations"]} == broken
    assert all(r["checked"] > 0 for r in report["properties"].values())


def test_refine_sends_counterexamples_and_leaves_c_unchanged(tmp_path):
    run = make_run(tmp_path / "run", BAD_COLLISION)
    repair_run(run, llm=FakeLLM())
    llm = FakeLLM(answer(CRASH), answer(GOOD))
    summary = refine_run(run, llm=llm)
    assert (summary["initial_ok"], summary["final_ok"], summary["kept_attempt"]) == (False, True, 2)
    assert "hits an obstacle" in llm.conversations[0][-1]["content"]
    assert "KeyError" in llm.conversations[1][-1]["content"]
    assert reward_of(run) == BAD_COLLISION
    assert reward_of(run / "variation").strip() == GOOD.strip()


def test_refine_keeps_best_executable_attempt(tmp_path):
    run = make_run(tmp_path / "run", SPARSE)
    repair_run(run, llm=FakeLLM())
    summary = refine_run(run, max_attempts=2, llm=FakeLLM(answer(BAD_COLLISION), answer(CRASH)))
    assert not summary["final_ok"] and summary["kept_attempt"] in (0, 1)
    assert validate_source(reward_of(run / "variation"))["ok"]


def test_process_runs(tmp_path):
    make_run(tmp_path / "a", GOOD)
    make_run(tmp_path / "b", CRASH)
    rows = process_runs(tmp_path, llm=FakeLLM(answer(GOOD)))
    assert [row["repair"]["initial_ok"] for row in rows] == [True, False]
    assert all(row["refine"]["final_ok"] for row in rows)
