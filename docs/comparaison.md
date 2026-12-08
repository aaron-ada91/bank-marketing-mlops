# Comparaison des modèles

Recherche des hyperparamètres avec `GridSearchCV` sur le **train seulement** (27 126 clients),
validation croisée `StratifiedKFold(3, shuffle=True, random_state=42)`,
métrique : **PR AUC** (`average_precision`).

Commande : `uv run python -m mlops_projet.models.tuning --model <modèle> --scaler <normalisation>`

> **Écart avec les contrôles du TP.** Notre jeu de features contient une colonne de plus que celui
> du TP : `a_un_credit` (exercice complémentaire de la séance 2). Elle est rangée dans les colonnes
> numériques du pipeline (10 au lieu de 9), ce qui donne 47 colonnes après préparation au lieu de 46.
> Les PR AUC et les coûts bougent donc de quelques millièmes ou de quelques centaines d'euros, mais
> **les meilleurs réglages et le classement des modèles sont identiques à ceux du TP**.

## Partie 1 — Meilleure PR AUC (CV) : 4 modèles × 3 normalisations

| Modèle | standard | robust | minmax |
|---|---|---|---|
| logreg | 0.390 | 0.390 | 0.390 |
| hgb | **0.428** | **0.428** | **0.428** |
| rf | 0.417 | 0.417 | 0.418 |
| knn | 0.332 | 0.317 | 0.345 |

## Meilleur réglage de chaque modèle

| Modèle | standard | robust | minmax |
|---|---|---|---|
| logreg | `C=1.0` | `C=1.0` | `C=1.0` |
| hgb | `learning_rate=0.05`, `max_depth=None` | idem | idem |
| rf | `max_depth=None`, `min_samples_leaf=5` | idem | idem |
| knn | `n_neighbors=100` | `n_neighbors=100` | `n_neighbors=100` |

## Partie 1 — Questions

### 1. Quel modèle la normalisation ne change-t-elle pas ? Lequel change-t-elle le plus ? Pourquoi ?

- **hgb et rf ne changent pas** (0.428 et 0.417 partout, à 0.001 près). Ce sont des arbres : ils
  découpent les données avec des **seuils** du type « `balance` < 300 ». Normaliser une colonne
  déplace le seuil mais ne change pas l'ordre des clients, donc les découpages sont les mêmes.
- **logreg ne change presque pas** (0.390 partout). Elle multiplie chaque colonne par un **poids** :
  si l'échelle d'une colonne change, le poids appris compense. Seule la régularisation (`C`) est un
  peu sensible à l'échelle, d'où les petits écarts pour `C=0.01`.
- **knn change le plus** (de 0.317 à 0.345). Il compare les clients par leur **distance** : une
  colonne qui garde de grandes valeurs écrase toutes les autres dans le calcul de la distance.

### 2. Pourquoi knn est-il le moins bon avec RobustScaler ?

`pdays.describe()` donne : 1er quartile = médiane = 3e quartile = **-1** (au moins 75 % des clients
n'ont jamais été contactés), maximum = 871.

RobustScaler divise par l'écart entre le 1er et le 3e quartile, qui vaut ici **0**. Pour ne pas
diviser par zéro, scikit-learn divise alors par 1 : `pdays` n'est **pas réduite** et garde des
valeurs jusqu'à environ 870, alors que les autres colonnes tournent autour de 0. Dans la distance
de knn, `pdays` domine tout le reste : les « voisins » d'un client sont surtout ceux qui ont le même
`pdays`, pas ceux qui lui ressemblent vraiment.

### 3. En standard, le meilleur k de knn est 100, le bord de la grille. Que faire ?

Quand le meilleur réglage est au bord de la grille, le vrai optimum est peut-être au-delà : il faut
**élargir la grille** et relancer la recherche, jusqu'à ce que le meilleur k soit à l'intérieur.

Nous l'avons fait (standard, mêmes plis) :

| k | 100 | 200 | 400 |
|---|---|---|---|
| PR AUC (CV) | 0.332 | **0.333** | 0.329 |

L'optimum est autour de k = 200, mais le gain est négligeable (+0.001) : knn reste nettement
derrière les autres modèles, donc élargir la grille ne change pas notre choix.

### 4. Pourquoi chercher sur le train seulement, jamais sur la validation ni le test ?

Chaque jeu a un rôle : le **train** sert à apprendre (y compris à choisir les hyperparamètres), la
**validation** sert à choisir le modèle et le seuil, le **test** sert à annoncer le résultat final.
Si on réglait les hyperparamètres sur la validation ou le test, ces données auraient servi à
construire le modèle : ce serait une **fuite de données**. Le score obtenu serait trop optimiste et
ne dirait plus rien de la performance sur de vrais nouveaux clients.

## Partie 3 — Les 4 modèles suivis dans MLflow (normalisation standard)

Commande : `uv run python -m mlops_projet.models.train --model <modèle>`, runs triés par `cout_val`.

| Modèle | seuil | cv_pr_auc | pr_auc (test) | cout_val | cout_test |
|---|---|---|---|---|---|
| **hgb** | 0.10 | **0.428** | **0.453** | **28 395 €** | **28 650 €** |
| rf | 0.15 | 0.417 | 0.444 | 29 560 € | 29 810 € |
| logreg | 0.10 | 0.390 | 0.407 | 32 185 € | 31 330 € |
| knn | 0.10 | 0.332 | 0.359 | 32 620 € | 33 120 € |

Contrôle du TP (`cout_val`) : logreg 32 165 € · hgb 28 800 € · rf 29 655 € · knn 32 290 €.
Mêmes seuils et même classement ; les écarts viennent de la colonne `a_un_credit`.

## Partie 3 — Questions

### 1. Quel modèle choisissez-vous, et pourquoi ?

Nous choisissons **hgb** (`HistGradientBoostingClassifier`, `learning_rate=0.05`,
`max_depth=None`, seuil 0.10). C'est le modèle qui coûte le moins cher à la banque en validation :
**28 395 €**, soit 1 165 € de moins que rf, 3 790 € de moins que logreg et 4 225 € de moins que knn.
C'est aussi celui qui a la meilleure PR AUC, en validation croisée (0.428) comme en test (0.453) :
il classe le mieux les clients du plus probable au moins probable. Enfin, la normalisation ne
l'influence pas, ce qui le rend plus robuste.

### 2. Pourquoi choisir sur `cout_val` et pas sur `cout_test` ?

Le test doit rester **des données jamais utilisées pour décider quoi que ce soit**, pour que le coût
annoncé soit honnête. Si on choisissait le modèle (ou le seuil) d'après `cout_test`, on
sélectionnerait celui qui a eu de la chance sur ces 9 043 clients précis : le test deviendrait une
deuxième validation et le chiffre annoncé serait trop optimiste. On **choisit** donc sur la
validation (`cout_val`), puis on **annonce** une seule fois le résultat du modèle choisi sur le test
(`cout_test` = 28 650 € pour hgb).

## TP4 Partie 1 — Registre de modèles

### 1. Pourquoi l'API de la séance 5 chargera-t-elle `@champion`, et non `version 2` ?

Parce que le numéro de version ne bouge jamais : `version 2`, ce sera toujours ce hgb-là. Si
l'API chargeait `version 2` en dur, il faudrait modifier son code et la redéployer à chaque fois
qu'on change de modèle. Avec `@champion`, l'API demande juste « le modèle de prod » : pour passer
à un nouveau modèle, ou revenir à l'ancien si le nouveau pose problème, on déplace l'étiquette dans
le registre et le code de l'API ne change pas.

### 2. Pourquoi le challenger doit-il être un autre type de modèle ?

Le challenger, c'est notre roue de secours. Si on prenait un autre hgb (même algo, réglage un peu
différent), il ferait à peu près les mêmes erreurs, sur les mêmes clients, et il réagirait pareil
si les données changent : le jour où le champion lâche, il lâcherait sans doute avec. Avec un
autre type de modèle (ici rf face à hgb), les erreurs ne sont pas les mêmes, donc c'est un vrai
plan B, et comparer les deux nous apprend vraiment quelque chose.
