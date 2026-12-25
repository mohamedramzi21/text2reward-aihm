"""Enchaîne toute la partie LLM : génération, correction par exécution (papier), puis variation.

Les étapes déjà faites ne sont pas refaites, donc la commande peut être relancée après une coupure.

Usage :
    python -m text2reward.run_llm                  traite les runs existants
    python -m text2reward.run_llm --n-samples 5    ajoute 5 générations, puis traite tous les runs
"""

import argparse
from datetime import datetime

from dotenv import load_dotenv

from text2reward.generation.generate import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    GENERATED_DIR,
    REPO_ROOT,
    call_llm,
    generate_one,
)
from text2reward.generation.prompt import DEFAULT_INSTRUCTION
from text2reward.generation.repair import repair_run
from text2reward.variation.refine import refine_run


def process_runs(generated_dir=GENERATED_DIR, llm=call_llm) -> list[dict]:
    """Applique repair puis refine à chaque run et retourne une ligne de bilan par run."""
    rows = []
    for meta_file in sorted(generated_dir.glob("*/meta.json")):
        run_dir = meta_file.parent
        repair = repair_run(run_dir, llm=llm)
        refine = refine_run(run_dir, llm=llm) if repair["final_ok"] else None
        rows.append({"run_id": run_dir.name, "repair": repair, "refine": refine})
    return rows


def print_summary(rows: list[dict]) -> None:
    def label(ok):
        return "OK" if ok else "ÉCHEC"

    for row in rows:
        repair, refine = row["repair"], row["refine"]
        line = (f"{row['run_id']} | exécution : {label(repair['initial_ok'])} -> {label(repair['final_ok'])} "
                f"({repair['n_corrections']} corr.)")
        if refine:
            line += (f" | propriétés : {label(refine['initial_ok'])} -> {label(refine['final_ok'])} "
                     f"({refine['n_corrections']} corr.)")
        print(line)

    refined = [row["refine"] for row in rows if row["refine"]]
    print(f"\n{'Taux d échec':<28}{'avant':>8}{'après':>8}")
    for name, items in (("exécution (papier)", [row["repair"] for row in rows]), ("propriétés (variation)", refined)):
        if items:
            before = sum(not item["initial_ok"] for item in items)
            after = sum(not item["final_ok"] for item in items)
            print(f"{name:<28}{f'{before}/{len(items)}':>8}{f'{after}/{len(items)}':>8}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lance toute la partie LLM du projet.")
    parser.add_argument("--n-samples", type=int, default=0, help="Nombre de nouvelles générations.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for k in range(args.n_samples):
        run_id = f"{stamp}_{args.model}_s{k}"
        generate_one(DEFAULT_INSTRUCTION, args.model, DEFAULT_MAX_TOKENS, None, run_id)
        print(f"[{k + 1}/{args.n_samples}] {run_id} généré")
    print_summary(process_runs())


if __name__ == "__main__":
    main()
