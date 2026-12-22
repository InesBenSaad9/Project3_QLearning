# Task 4 — Expériences A : effet de α et γ

**Objectif :** étudier comment le taux d'apprentissage α et le facteur d'actualisation γ influencent l'apprentissage de l'agent Q-Learning sur MountainCar-v0, et vérifier les résultats de l'article (Chavali et al., 2022) avec plusieurs seeds.

## Fichiers

| Fichier | Contenu |
|---|---|
| `Task4_Experiments_alpha_gamma.ipynb` | Notebook Colab complet (expériences, tableau, courbes, grille α × γ) |
| `task4_results.csv` | Résultats bruts : une ligne par (α, γ, seed) |
| `task4_learning_curves.png` | Courbes d'apprentissage (moyenne ± écart-type sur 3 seeds) |

## Lancer

Ouvrir le notebook dans Google Colab et exécuter les cellules dans l'ordre. La première cellule clone le dépôt et importe `train()` et `evaluate_greedy()` depuis `task3-qlearning/qagent.py`.
Durée : environ 5 min par run, soit environ 45 min pour les 9 runs principaux et 15 min pour la grille complémentaire.

## Protocole

- Agent : Q-Learning tabulaire de la Task 3 (`qagent.py`)
- Discrétisation 12 × 12, décroissance log (decay = 100), ε min = 0.01, 20 000 épisodes
- En mode log, α décroît de 1 jusqu'à la valeur indiquée (0.008 ou 0.05)
- Configurations de l'article (un paramètre changé à la fois) :
  - α = 0.008, γ = 0.99 (référence)
  - α = 0.05, γ = 0.99 (effet de α)
  - α = 0.008, γ = 0.55 (effet de γ)
- Seeds : 42, 123, 7 (mêmes que la Task 3)
- Mesure : score greedy (ε = 0) moyen sur 500 épisodes d'évaluation, puis moyenne ± écart-type sur les 3 seeds

## Résultats

| Configuration | Seed 42 | Seed 123 | Seed 7 | Moyenne ± std | Article |
|---|---|---|---|---|---|
| α 0.008, γ 0.99 (réf.) | −122.2 | −183.5 | −153.3 | **−153.0 ± 30.6** | −108 |
| α 0.05, γ 0.99 | −175.6 | −165.6 | −125.7 | **−155.6 ± 26.4** | −164 |
| α 0.008, γ 0.55 | −144.8 | −166.4 | −197.9 | **−169.7 ± 26.7** | −200 |

Analyse complémentaire (grille α × γ) :

| | γ = 0.99 | γ = 0.55 |
|---|---|---|
| α = 0.008 | −153.0 | −169.7 |
| α = 0.05 | −155.6 | −192.4 ± 10.6 |

## Conclusions

1. **Reproductibilité :** la configuration de référence redonne exactement les scores de la Task 3 (−122.2 / −183.5 / −153.3).
2. **γ :** un γ faible (0.55) ralentit fortement l'apprentissage (courbe en retard jusqu'à environ 17 500 épisodes, score moyen le plus faible) sans l'empêcher totalement, contrairement au −200 de l'article.
3. **α :** α = 0.05 progresse plus vite pendant l'entraînement mais atteint le même score final que α = 0.008 (−155.6 vs −153.0). L'effet négatif de α rapporté par l'article n'est pas retrouvé.
4. **Interaction :** l'effet de α dépend de γ. Avec γ = 0.99, α = 0.05 ne change presque rien ; avec γ = 0.55, il dégrade fortement le score (−192.4 vs −169.7).
5. **Variance :** l'écart-type entre seeds (≈ 27–31) est du même ordre que les écarts entre configurations. Un seul run, comme dans l'article, ne suffit pas pour conclure.
6. **Écart avec −108 :** l'article ne précise ni le nombre d'épisodes, ni la formule du decay, ni le seed, ni le calcul du score. Notre mesure (moyenne greedy sur 500 épisodes et 3 seeds) est plus stricte.
