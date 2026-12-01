# Comparaison des modèles

Recherche des hyperparamètres avec `GridSearchCV` sur le **train seulement** (27 126 clients),
validation croisée `StratifiedKFold(3, shuffle=True, random_state=42)`,
métrique : **PR AUC** (`average_precision`).

Commande : `uv run python -m mlops_projet.models.tuning --model <modèle> --scaler <normalisation>`

## Meilleure PR AUC (CV) : 4 modèles × 3 normalisations

| Modèle | standard | robust | minmax |
|---|---|---|---|
| logreg | 0.390 | 0.390 | 0.390 |
| hgb | **0.430** | **0.430** | **0.430** |
| rf | 0.416 | 0.416 | 0.416 |
| knn | 0.337 | 0.317 | 0.351 |

Meilleur modèle : **hgb** (PR AUC = 0.430), quelle que soit la normalisation.

> rf obtient 0.416 contre 0.417 dans le contrôle du TP : écart de 0.001, sans doute dû à la
> version de scikit-learn. Le meilleur réglage trouvé est le même.

## Meilleur réglage de chaque modèle

| Modèle | standard | robust | minmax |
|---|---|---|---|
| logreg | `C=1.0` | `C=1.0` | `C=1.0` |
| hgb | `learning_rate=0.05`, `max_depth=None` | idem | idem |
| rf | `max_depth=None`, `min_samples_leaf=5` | idem | idem |
| knn | `n_neighbors=100` | `n_neighbors=50` | `n_neighbors=100` |

## Questions

Les réponses aux 4 questions sont à compléter.

1. Quel modèle la normalisation ne change-t-elle pas ? Lequel change-t-elle le plus ? Pourquoi (seuils, poids, distances) ?
2. Pourquoi knn est-il le moins bon avec RobustScaler ? (indice : `describe()` sur `pdays`)
3. En standard, le meilleur k de knn est 100, le bord de la grille. Que faire ?
4. Pourquoi chercher sur le train seulement, jamais sur la validation ni le test ?
