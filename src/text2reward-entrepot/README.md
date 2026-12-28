# Text2Reward dans un entrepôt

Deux consignes en français demandent de privilégier la rapidité ou de ménager un colis fragile. Sur chaque plan, un passage direct traverse un sol irrégulier. Un détour permet de l’éviter. Les deux agents ont accès aux mêmes cases et observent la direction du quai, la zone irrégulière et les rayons de visibilité.

Le premier essai fragile ajoute une pénalité au score express. L’agent peut osciller près du raccourci. La version corrigée mesure la progression selon le coût restant jusqu’au quai, calculé sur la carte en ajoutant un coût au sol irrégulier. Cette information sert à calculer la récompense pendant l’apprentissage. La politique choisit ses actions à partir de ses observations.

Le dossier contient les trois fonctions Python et le prompt qui décrit leur contrat. Les fonctions sont intégrées à cette démonstration. La comparaison porte sur ces fonctions de récompense.

## Voir et reproduire les résultats

Ouvrir le fichier demo-entrepot.html dans un navigateur. Les plans, graines, mesures et trajets sont intégrés au fichier. Le bouton de lecture anime les actions enregistrées par PPO. Le CSV contient aussi les épisodes qui dépassent la limite de 40 pas. Le champ rough compte les pas passés sur sol irrégulier. Une livraison sans secousse atteint le quai avec rough égal à zéro.

L’expérience finale utilise 231 plans d’apprentissage. Six plans pilotes servent au diagnostic initial. L’évaluation finale utilise six autres plans avec quatre couples de quais. Les cinq graines fournies donnent 120 essais par condition. Les plans partagent la même structure d’entrepôt et varient par la position de leurs passages et du sol irrégulier.

## Relancer sur le GPU de la fac

Téléverser puis extraire text2reward-entrepot.zip dans JupyterLab. Ouvrir un notebook sur une session avec GPU attribué, puis lancer cette cellule. Le noyau doit déjà disposer de Stable-Baselines3, Gymnasium, PyTorch CUDA et NumPy. Le script utilise le Python de ce noyau et ne contacte aucune API.

~~~python
import os
import subprocess
import sys
from pathlib import Path

projet = Path.home() / "text2reward-entrepot"
sortie = projet / "experiences" / "fac-gpu-01"

subprocess.run(
    [sys.executable, "entrainer.py", "--device", "cuda", "--out", str(sortie)],
    cwd=projet,
    env={**os.environ, "OMP_NUM_THREADS": "1"},
    check=True,
)
subprocess.run(
    [sys.executable, "exporter.py",
     "--results", str(sortie / "trajectoires.json"),
     "--out", str(sortie / "demo-entrepot.html")],
    cwd=projet,
    check=True,
)
~~~

Adapter le chemin projet si le ZIP a été extrait dans un sous-dossier. Pour un essai d’installation, ajouter les arguments --steps 1024 --seeds 0. Pour rejouer une expérience complète, conserver les valeurs par défaut de 65 536 pas et cinq graines. Réserver un nouveau dossier de sortie à chaque relance.
