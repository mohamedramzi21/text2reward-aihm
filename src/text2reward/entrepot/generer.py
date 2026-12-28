"""Génère les récompenses de l'entrepôt avec un LLM, puis les corrige par retour d'exécution (papier, §2.2).

Chaque essai est gardé dans results/entrepot/<config>/<run_id>/ : prompt, réponse brute, code, modèle,
tokens et corrections. Aucun essai n'est écarté.

Usage :
    python -m text2reward.entrepot.generer                       3 essais par configuration
    python -m text2reward.entrepot.generer --configs fragile --n-samples 1
"""

import argparse
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from text2reward.entrepot.contrat import CONFIGS, build_warehouse_prompt, load_instruction, validate_warehouse
from text2reward.generation.generate import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    REPO_ROOT,
    call_llm,
    generate_from_prompt,
)
from text2reward.generation.repair import repair_run

WAREHOUSE_RESULTS = REPO_ROOT / "results" / "entrepot"


def generate_warehouse(config: str, run_id: str, model: str = DEFAULT_MODEL, llm=call_llm,
                       results_dir: Path = WAREHOUSE_RESULTS) -> dict:
    """Une génération zero-shot suivie de la correction par exécution. Retourne le bilan de repair."""
    meta = {"config": config, "method": "zero-shot", "instruction": load_instruction(config),
            "model": model, "max_tokens": DEFAULT_MAX_TOKENS, "temperature": None}
    run_dir = generate_from_prompt(build_warehouse_prompt(config), results_dir / config / run_id, meta, llm)
    return repair_run(run_dir, llm=llm, check=validate_warehouse)


def print_result(name: str, summary: dict) -> None:
    before, after = ("OK" if summary[key] else "ÉCHEC" for key in ("initial_ok", "final_ok"))
    print(f"{name} | exécution : {before} -> {after} ({summary['n_corrections']} corr.)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Génère les récompenses de l'entrepôt avec un LLM.")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--n-samples", type=int, default=3)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for config in args.configs:
        for k in range(args.n_samples):
            run_id = f"{stamp}_{args.model}_s{k}"
            print_result(f"{config}/{run_id}", generate_warehouse(config, run_id, args.model))


if __name__ == "__main__":
    main()
