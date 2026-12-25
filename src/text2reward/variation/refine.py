"""Correction par contre-exemples : on renvoie au LLM les cas où sa récompense viole une propriété.

VARIATION DU PROJET : cette étape n'est pas dans Text2Reward (voir property_tests.py).

Départ : la récompense de la condition C (après repair.py), qui n'est jamais modifiée.
Résultat : results/generated/<run_id>/variation/reward.py. Les deux partent de la même génération,
donc la comparaison C / variation mesure uniquement l'effet de cette étape.
Si C passe déjà tous les tests, la variation est identique à C.

Usage :
    python -m text2reward.variation.refine results/generated/<run_id>
"""

import argparse
from pathlib import Path

from dotenv import load_dotenv

from text2reward.generation.generate import REPO_ROOT, call_llm
from text2reward.generation.repair import (
    DEFAULT_MAX_ATTEMPTS,
    Attempt,
    correction_loop,
    execution_feedback,
    read_json,
    total_tokens,
    write_json,
)
from text2reward.variation.property_tests import count_violations, validate_properties

PROPERTY_DESCRIPTIONS = {
    "finite": "The reward must always be a finite number.",
    "progress": "From the same cell, moving closer to the goal must give more reward than moving farther from it.",
    "collision": "A collision must give less reward than moving closer to the goal, and never a positive reward.",
}

PROPERTY_FEEDBACK = """Your reward function runs without error, but it does not always encourage the requested behavior. I tested it on simple situations and found these counterexamples:

{details}

Cells are (row, col). Please fix the reward function so that these properties hold in every situation, not only in these examples. Keep the same signature and the same task, and put the complete corrected function, with its imports, in a single ```python code block."""


def property_feedback(report: dict) -> str:
    if not report["execution_ok"]:
        return execution_feedback(report)
    blocks = []
    for name, result in report["properties"].items():
        if result["violations"]:
            lines = [f"{PROPERTY_DESCRIPTIONS[name]} Violated in {result['violations']} of {result['checked']} cases:"]
            lines += [f"- {example}" for example in result["counterexamples"]]
            blocks.append("\n".join(lines))
    return PROPERTY_FEEDBACK.format(details="\n\n".join(blocks))


def refine_run(run_dir, max_attempts: int = DEFAULT_MAX_ATTEMPTS, llm=call_llm) -> dict:
    """Applique les tests de propriétés et la correction. Retourne (et sauvegarde) le bilan."""
    run_dir = Path(run_dir)
    out_dir = run_dir / "variation"
    summary_file = out_dir / "variation.json"
    if summary_file.exists():
        return read_json(summary_file)
    repair_file = run_dir / "repair" / "repair.json"
    if not repair_file.exists():
        raise FileNotFoundError("lancer d'abord text2reward.generation.repair sur ce run")
    if not read_json(repair_file)["final_ok"]:
        raise ValueError("le code de ce run ne s'exécute pas, même après correction")
    out_dir.mkdir(exist_ok=True)

    source = (run_dir / "reward.py").read_text(encoding="utf-8")
    first = Attempt(source, validate_properties(source))
    if not first.report["execution_ok"]:
        raise RuntimeError(f"vérification impossible : {first.report['errors']}")
    messages = [
        {"role": "user", "content": (run_dir / "prompt.txt").read_text(encoding="utf-8")},
        {"role": "assistant", "content": f"```python\n{source.strip()}\n```"},
    ]
    attempts = correction_loop(messages, first, validate_properties, property_feedback,
                               read_json(run_dir / "meta.json"), out_dir, max_attempts, llm)

    # Le premier essai s'exécute toujours : on garde l'essai exécutable qui a le moins d'échecs.
    usable = [k for k, attempt in enumerate(attempts) if attempt.report.get("execution_ok")]
    kept = min(usable, key=lambda k: count_violations(attempts[k].report))
    (out_dir / "reward.py").write_text(attempts[kept].source, encoding="utf-8")
    summary = {
        "initial_ok": first.report["ok"],
        "final_ok": attempts[kept].report["ok"],
        "n_corrections": len(attempts) - 1,
        "kept_attempt": kept,
        "max_attempts": max_attempts,
        **total_tokens(attempts),
        "attempts": [{"errors": a.report["errors"], "properties": a.report.get("properties")} for a in attempts],
    }
    write_json(summary_file, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Corrige une récompense par contre-exemples (variation).")
    parser.add_argument("run_dir", help="Dossier results/generated/<run_id>")
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    summary = refine_run(args.run_dir, args.max_attempts)
    print(f"avant : {'OK' if summary['initial_ok'] else 'ÉCHEC'} | après : "
          f"{'OK' if summary['final_ok'] else 'ÉCHEC'} | corrections : {summary['n_corrections']}")


if __name__ == "__main__":
    main()
