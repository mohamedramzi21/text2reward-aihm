"""Regroupe les résultats, puis fait les tableaux et les courbes d'apprentissage (aucun entraînement ici).

Chaque ligne est la moyenne des entraînements d'une condition, la bande leur écart-type.

Usage :
    python -m text2reward.training.courbes
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

from text2reward.training.commun import RAW, RESULTS

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

GRID_SERIES = [("B", "B : référence experte", BLUE), ("C", "C : écrite par le LLM", ORANGE),
               ("A", "A : sparse", AQUA)]
WAREHOUSE_PANELS = [
    ("Livraison express : trajet le plus court",
     [("expert_express", "Référence experte", BLUE), ("llm_express", "LLM (3 récompenses)", ORANGE)]),
    ("Colis fragile : livré sans secousse",
     [("expert_fragile", "Référence experte", BLUE), ("llm_fragile", "LLM (3 récompenses)", ORANGE),
      ("llm_fragile_cout", "LLM avec smooth_cost (3)", AQUA)]),
]


RUN_KEYS = ["condition", "reward", "seed"]
ROW_KEYS = ["steps", "start", "goal", "plan", "dock"]


def consolidate() -> None:
    """Regroupe les fichiers de results/raw dans <expérience>_<type>.csv. Un entraînement refait remplace l'ancien."""
    for folder in sorted(RAW.glob("*/*/")):
        target = RESULTS / f"{folder.parent.name}_{folder.name}.csv"
        new = pd.concat([pd.read_csv(file) for file in sorted(folder.glob("*.csv"))], ignore_index=True)
        runs = [key for key in RUN_KEYS if key in new]
        if target.exists():
            old = pd.read_csv(target)
            replaced = old.set_index(runs).index.isin(new.set_index(runs).index)
            new = pd.concat([old[~replaced], new], ignore_index=True)
        order = runs + [key for key in ROW_KEYS if key in new and folder.name != "bilans"
                        and not (key == "steps" and folder.name == "episodes")]
        target.parent.mkdir(parents=True, exist_ok=True)
        new.sort_values(order).to_csv(target, index=False)


def load(experiment: str, kind: str) -> pd.DataFrame:
    data = pd.read_csv(RESULTS / f"{experiment}_{kind}.csv")
    if experiment == "entrepot":
        # Les deux références experte sont distinguées par leur nom, les récompenses du LLM par leur groupe.
        data["condition"] = data["group"].where(~data["group"].str.startswith("expert"), data["reward"])
    return data


def table(experiment: str, metrics: list[str]) -> pd.DataFrame:
    """Moyenne et écart-type par condition, calculés sur les entraînements."""
    groups = load(experiment, "bilans").groupby("condition")
    result = groups[metrics].agg(["mean", "std"]).round(3)
    result.columns = [f"{metric}_{'moyenne' if stat == 'mean' else 'ecart_type'}" for metric, stat in result.columns]
    result.insert(0, "entrainements", groups.size())
    return result


def draw(axis, curves: pd.DataFrame, series, title: str) -> None:
    for condition, label, color in series:
        points = curves[curves["condition"] == condition].groupby("steps")["success_rate"].agg(["mean", "std"])
        steps, mean, std = points.index / 1000, points["mean"] * 100, points["std"].fillna(0) * 100
        axis.fill_between(steps, (mean - std).clip(0), (mean + std).clip(upper=100), color=color, alpha=0.12, lw=0)
        axis.plot(steps, mean, color=color, lw=2, solid_capstyle="round", solid_joinstyle="round", label=label)
        axis.plot(steps[-1], mean.iloc[-1], "o", ms=8, color=color, mec="white", mew=2, clip_on=False, zorder=5)
    axis.set_title(title, loc="left", fontsize=11, color=INK, pad=12)
    axis.set_xlabel("Pas d'entraînement (milliers)", color=MUTED)
    axis.set_ylim(0, 101)
    axis.set_xlim(left=0)
    axis.set_yticks(range(0, 101, 25), [f"{tick} %" for tick in range(0, 101, 25)])
    axis.grid(axis="y", color=GRID, lw=1)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, length=0)
    for side, spine in axis.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(AXIS)
    axis.legend(frameon=False, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=9)


def save(figure, name: str) -> None:
    figure.savefig(RESULTS / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    consolidate()
    installed = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next(f for f in ("Segoe UI", "Arial", "DejaVu Sans") if f in installed)
    grid = table("grille", ["success_rate", "steps_on_success", "collisions", "cpu_seconds"])
    grid.to_csv(RESULTS / "tableau_grille.csv")
    figure, axis = plt.subplots(figsize=(7, 4))
    draw(axis, load("grille", "courbes"), GRID_SERIES, "Grille 7 x 7 : cible atteinte sur les 312 paires de test")
    save(figure, "courbes_grille.png")

    warehouse = table("entrepot", ["success_rate", "delivery_rate", "rough_steps", "collisions", "cpu_seconds"])
    warehouse.to_csv(RESULTS / "tableau_entrepot.csv")
    curves = load("entrepot", "courbes")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for axis, (title, series) in zip(axes, WAREHOUSE_PANELS):
        draw(axis, curves, series, title)
    save(figure, "courbes_entrepot.png")
    print(grid.to_string(), warehouse.to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
