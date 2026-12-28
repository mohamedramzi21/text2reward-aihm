"""Correction du code par retour d'exécution (Text2Reward, §2.2 « Reducing error with code execution »).

Le code généré est exécuté (sandbox.py). S'il échoue, l'erreur est renvoyée au LLM dans la même
conversation, qui réécrit la fonction ; on recommence jusqu'à ce que le code s'exécute sans erreur.
Écart avec le papier : la boucle est bornée (DEFAULT_MAX_ATTEMPTS corrections) pour limiter le coût.

Le résultat est la condition C : results/generated/<run_id>/reward.py. Tout est gardé dans repair/ :
    attempt_0_reward.py                       le code d'origine, avant correction
    attempt_<k>_feedback.txt / _response.md / _reward.py
    repair.json                               bilan : erreurs de chaque essai, tokens, succès final

Usage :
    python -m text2reward.generation.repair results/generated/<run_id>
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from text2reward.generation.generate import REPO_ROOT, call_llm, extract_reward_code
from text2reward.generation.sandbox import validate_source

DEFAULT_MAX_ATTEMPTS = 3

EXECUTION_FEEDBACK = """I executed your reward function in the code interpreter and it failed with the following errors:

{errors}

Please fix the code. Keep the same signature and the same task, and put the complete corrected function, with its imports, in a single ```python code block."""

NO_CODE_ERROR = "No complete ```python code block containing 'def compute_reward' was found in your answer."


@dataclass
class Attempt:
    """Un essai : le code (None si l'extraction a échoué) et son rapport de vérification."""

    source: str | None
    report: dict
    usage: dict | None = None


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def missing_code_report(stop_reason: str | None = None) -> dict:
    error = NO_CODE_ERROR
    if stop_reason == "max_tokens":
        error += " The answer was cut because it was too long: be more concise."
    return {"ok": False, "errors": [error], "values": {}, "ms_per_call": None}


def execution_feedback(report: dict) -> str:
    return EXECUTION_FEEDBACK.format(errors="\n".join(f"- {error}" for error in report["errors"]))


def correction_loop(messages, first, check, make_feedback, meta, out_dir, max_attempts, llm) -> list[Attempt]:
    """Renvoie les erreurs au LLM jusqu'à ce que check réussisse, ou max_attempts corrections.

    messages : conversation qui a mené au premier code. first : premier essai, déjà vérifié.
    """
    messages = list(messages)
    attempts = [first]
    while not attempts[-1].report["ok"] and len(attempts) <= max_attempts:
        k = len(attempts)
        feedback = make_feedback(attempts[-1].report)
        messages.append({"role": "user", "content": feedback})
        text, usage = llm(messages, meta["model"], meta["max_tokens"], meta["temperature"])
        messages.append({"role": "assistant", "content": text.strip() or "(empty answer)"})

        (out_dir / f"attempt_{k}_feedback.txt").write_text(feedback, encoding="utf-8")
        (out_dir / f"attempt_{k}_response.md").write_text(text, encoding="utf-8")
        try:
            source = extract_reward_code(text)
        except ValueError:
            attempts.append(Attempt(None, missing_code_report(usage.get("stop_reason")), usage))
            continue
        (out_dir / f"attempt_{k}_reward.py").write_text(source, encoding="utf-8")
        attempts.append(Attempt(source, check(source), usage))
    return attempts


def total_tokens(attempts: list[Attempt]) -> dict:
    usages = [attempt.usage for attempt in attempts if attempt.usage]
    return {key: sum(usage[key] for usage in usages) for key in ("input_tokens", "output_tokens")}


def repair_run(run_dir, max_attempts: int = DEFAULT_MAX_ATTEMPTS, llm=call_llm, check=validate_source) -> dict:
    """Corrige un run jusqu'à exécution sans erreur. Retourne (et sauvegarde) le bilan."""
    run_dir = Path(run_dir)
    out_dir = run_dir / "repair"
    summary_file = out_dir / "repair.json"
    if summary_file.exists():
        return read_json(summary_file)
    out_dir.mkdir(exist_ok=True)

    meta = read_json(run_dir / "meta.json")
    reward_file = run_dir / "reward.py"
    if reward_file.exists():
        source = reward_file.read_text(encoding="utf-8")
        (out_dir / "attempt_0_reward.py").write_text(source, encoding="utf-8")
        first = Attempt(source, check(source))
    else:
        first = Attempt(None, missing_code_report(meta.get("stop_reason")))

    messages = [
        {"role": "user", "content": (run_dir / "prompt.txt").read_text(encoding="utf-8")},
        {"role": "assistant",
         "content": (run_dir / "response.md").read_text(encoding="utf-8").strip() or "(empty answer)"},
    ]
    attempts = correction_loop(messages, first, check, execution_feedback, meta, out_dir, max_attempts, llm)

    last = attempts[-1]
    if last.report["ok"] and len(attempts) > 1:
        reward_file.write_text(last.source, encoding="utf-8")
    write_json(run_dir / "validation.json", last.report)
    summary = {
        "initial_ok": first.report["ok"],
        "final_ok": last.report["ok"],
        "n_corrections": len(attempts) - 1,
        "max_attempts": max_attempts,
        **total_tokens(attempts),
        "errors_per_attempt": [attempt.report["errors"] for attempt in attempts],
    }
    write_json(summary_file, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Corrige une récompense générée par retour d'exécution.")
    parser.add_argument("run_dir", help="Dossier results/generated/<run_id>")
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    summary = repair_run(args.run_dir, args.max_attempts)
    print(f"avant : {'OK' if summary['initial_ok'] else 'ÉCHEC'} | après : "
          f"{'OK' if summary['final_ok'] else 'ÉCHEC'} | corrections : {summary['n_corrections']}")


if __name__ == "__main__":
    main()
