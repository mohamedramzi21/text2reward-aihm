"""Améliore une récompense à partir d'un retour humain (Text2Reward, §2.3 et annexe C).

À utiliser après un entraînement. Comme dans le papier (§3.4), la personne qui donne le retour regarde
seulement les trajets et la courbe d'apprentissage, sans lire le code : elle décrit ce que fait le robot
et ce qu'elle attend, pas la formule à écrire.

Le résultat est un nouveau run, <run_id>_iter1 puis _iter2, à côté de l'original qui n'est pas modifié.

Usage :
    python -m text2reward.entrepot.retour_humain results/entrepot/<config>/<run_id> ^
        --description "ce que fait le robot" --feedback "ce qu'il devrait faire"
"""

import argparse
import json
import re
from pathlib import Path

from dotenv import load_dotenv

from text2reward.entrepot.contrat import build_feedback_prompt, build_warehouse_prompt, validate_warehouse
from text2reward.entrepot.generer import print_result
from text2reward.generation.generate import REPO_ROOT, call_llm, generate_from_prompt
from text2reward.generation.repair import repair_run


def improve(run_dir, description: str, feedback: str, llm=call_llm) -> tuple[Path, dict]:
    """Crée l'itération suivante du run. Retourne (nouveau dossier, bilan de repair)."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    code = (run_dir / "reward.py").read_text(encoding="utf-8")
    prompt = build_feedback_prompt(build_warehouse_prompt(meta["config"]), code, description, feedback)

    base, _, iteration = re.fullmatch(r"(.+?)(_iter(\d+))?", run_dir.name).groups()
    new_dir = run_dir.parent / f"{base}_iter{int(iteration or 0) + 1}"
    kept = {key: meta[key] for key in ("config", "instruction", "model", "max_tokens", "temperature")}
    new_meta = {**kept, "method": "human-feedback", "previous_run": run_dir.name,
                "description": description, "feedback": feedback}
    generate_from_prompt(prompt, new_dir, new_meta, llm)
    return new_dir, repair_run(new_dir, llm=llm, check=validate_warehouse)


def main() -> None:
    parser = argparse.ArgumentParser(description="Améliore une récompense à partir d'un retour humain.")
    parser.add_argument("run_dir", help="Dossier results/entrepot/<config>/<run_id>")
    parser.add_argument("--description", required=True, help="Ce que fait le robot après entraînement.")
    parser.add_argument("--feedback", required=True, help="Ce qu'il devrait faire.")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    new_dir, summary = improve(args.run_dir, args.description, args.feedback)
    print_result(new_dir.name, summary)


if __name__ == "__main__":
    main()
