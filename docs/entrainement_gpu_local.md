# Entraînement sur un GPU local (RTX 4070)

Campagne à durée fixe : 50 epochs, sans early stopping, avec le meilleur checkpoint de validation.
Tout le reste ne change pas (`configs/base.yaml` : découpage, augmentation, AdamW, LR, warm-up de 2 epochs,
batch effectif de 32). Le scheduler cosinus se recalcule seul selon le nombre d'epochs.

Les commandes sont pour PowerShell, à lancer dans le dossier du projet.

## 1. Installation (une fois)

```powershell
git clone https://github.com/Brahim-semlali/road-damage-tl.git
cd road-damage-tl
nvidia-smi
py -3.12 -m venv .venv
```

Installer d'abord PyTorch **version CUDA** avec la commande donnée par <https://pytorch.org/get-started/locally/>
(Windows, Pip, CUDA), en remplaçant `pip3` par `.venv\Scripts\python.exe -m pip`. Ensuite :

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

La dernière commande doit afficher `True` et le nom de la carte.

## 2. Données

Télécharger le [dataset Kaggle](https://www.kaggle.com/datasets/prudhvignv/road-damage-classification-and-assessment)
et l'extraire dans `data/raw/`, pour obtenir `data/raw/sih_road_dataset/good/...`.
**Ne pas relancer `make_splits`** : les découpages versionnés dans `data/splits/` doivent rester identiques.
Le lanceur vérifie que toutes les images sont présentes.

Images « route seule », nécessaires pour l'étape `road` seulement :

```powershell
.venv\Scripts\python.exe -m src.data.make_road_images --raw data/raw --out data/road
```

## 3. Campagne

| Étape | Commande | Contenu |
|---|---|---|
| 1. Test mémoire | `python -m src.campaign check` | Quelques batchs des 5 architectures, pic de mémoire GPU |
| 2. Pilote | `python -m src.campaign pilot` | 3 configurations à 50 epochs |
| 2 bis. Contrôle | `python -m src.campaign pilot --epochs 30` | Les mêmes à 30 epochs, sans early stopping |
| 3. Route seule | `python -m src.campaign road --seeds 42 43 44` | 5 modèles × 3 seeds |
| 4. Complet | `python -m src.campaign full` | Les 13 configurations image entière |

(`python` = `.venv\Scripts\python.exe`. Ajouter `--dry-run` pour voir les commandes sans rien lancer.)

- **Interruption :** relancer la même commande. Les runs finis sont sautés, le run coupé reprend à la dernière
  epoch terminée.
- **Mémoire insuffisante :** ajouter `--divide-batch 2` (ou 4) à toutes les étapes. Le batch effectif reste 32.
- **Stratégie de l'étape `road` :** choisie sur le F1 de **validation** si les 13 configurations ont été
  entraînées avec le même protocole (`full` avant `road`). Sinon, ce sont les stratégies de novembre 2026.
- **Étape 4 :** à lancer seulement si le pilote montre un gain à 50 epochs par rapport au contrôle à 30.

## 4. Résultats

Les runs vont dans `runs/e50/full`, `runs/e50/road`, `runs/e30/full`… : un dossier par protocole, pour ne jamais
mélanger des durées différentes dans une moyenne. Les anciens résultats (`results/`) ne sont pas modifiés.

```powershell
.venv\Scripts\python.exe -m src.compare --runs runs/e50/full --out results/e50_full
```

Chaque run contient maintenant aussi :
- `history.csv` : LR de la tête et du backbone, en plus des pertes, accuracies et du F1 de validation ;
- `curves.png` : accuracy, perte, F1 de validation, LR, avec la meilleure epoch ;
- `best.pt` (évalué sur le test) et `last.pt` (dernière epoch) ;
- `metrics.json` : seed, F1 de validation au meilleur checkpoint, rappel par classe.

## 5. À garder en tête

- La perte d'entraînement est calculée avec augmentation et dropout, celle de validation sans : la perte de
  validation peut être plus basse sans que ce soit une anomalie.
- Passer de 30 à 50 epochs change aussi la courbe du LR dès le début : on compare deux protocoles, pas
  l'effet isolé des 20 epochs en plus.
- Avec un seul run, un écart de F1 inférieur à environ 0,01 ne prouve rien (AlexNet varie de 0,002 à 0,006
  d'un run à l'autre avec la même seed).
- Les temps et latences de la RTX 4070 ne se comparent pas à ceux de la Tesla T4.
