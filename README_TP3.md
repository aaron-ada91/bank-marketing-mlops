# Bank Marketing — MLOps

Projet académique réalisé dans le cadre du module DevOps / MLOps de quatrième année à ESIEE Paris.

**Année universitaire :** 2026-2027  
**Filière :** Data Science & Intelligence Artificielle  
**Séance :** TP3 — Du pipeline à MLflow (release `v0.3.0`)

> Le compte rendu des séances 1 et 2 est conservé dans [`README_TP2.md`](README_TP2.md).

---

## 1. Auteurs

TP3 réalisé en binôme par :

- **Aaron ADA** — rôle A
- **Yassine AROUS** — rôle B

### Répartition du travail — TP3

Le TP prévoyait une répartition entre les deux rôles : A code le découpage, le coût métier et
`train.py` ; B code la préparation des colonnes, les modèles, la recherche d'hyperparamètres et ses
propres tests ; chaque Pull Request est relue par l'autre membre avant le merge.

Pendant la séance, l'ordinateur de Yassine AROUS ne parvenait plus à démarrer Windows, et ce pendant
environ deux heures. Pour ne pas bloquer l'avancement, **Aaron ADA a codé l'ensemble des étapes**
(rôles A et B), et **Yassine AROUS a relu et approuvé chaque Pull Request** avant son
intégration dans `main`.

| Étape | Fichier(s) | Branche | Développement | Relecture |
|---|---|---|---|---|
| P1 ② Découper les données | `data/split.py` | `feat/data-split` | Aaron ADA | Yassine AROUS |
| P1 ③ Préparation et 4 modèles | `models/pipeline.py` | `feat/pipeline` | Aaron ADA | Yassine AROUS |
| P1 ④ Coût métier | `models/evaluate.py` | `feat/business-cost` | Aaron ADA | Yassine AROUS |
| P1 ⑤ Hyperparamètres | `models/tuning.py` | `feat/tuning` | Aaron ADA | Yassine AROUS |
| P1 ⑥ Comparaison | `docs/comparaison.md` | `docs/comparaison` | Aaron ADA | Yassine AROUS |
| P2 Ruff et pytest | `pyproject.toml`, `tests/` | `test/quality` | Aaron ADA | Yassine AROUS |
| P3 Suivi MLflow | `models/train.py` | `feat/mlflow-tracking` | Aaron ADA | Yassine AROUS |

`main` est protégée : aucun commit direct, chaque étape passe par une branche, une Pull Request
relue et approuvée, puis un merge.

---

## 2. Objectif du projet

Une banque portugaise mène des campagnes de télémarketing pour vendre un dépôt à terme. Appeler un
client coûte du temps et de l'argent, et seuls 11,7 % des clients souscrivent. L'objectif du projet
est de **prédire la probabilité qu'un client souscrive**, afin de n'appeler que les clients les plus
prometteurs et de **réduire le coût de la campagne**.

Nous construisons ce modèle séance après séance en appliquant les pratiques MLOps : un code
versionné et relu, des données validées par un contrat, des features réutilisables, un pipeline
reproductible, des tests automatisés, et un suivi de chaque entraînement.

Le TP3 ajoute :

- un **découpage** train / validation / test stratifié ;
- un **pipeline scikit-learn** qui prépare les colonnes et compare **4 modèles** et **3 normalisations** ;
- une **recherche d'hyperparamètres** en validation croisée ;
- un **coût métier** pour choisir le seuil d'appel et le modèle ;
- la **qualité du code** avec Ruff et **36 tests** pytest ;
- le **suivi des entraînements** dans **MLflow**.

---

## 3. Jeu de données

Le projet utilise le dataset **Bank Marketing** de l'UCI Machine Learning Repository : chaque ligne
est un client contacté pendant une campagne, décrit par sa situation (âge, métier, solde, crédits…)
et par l'historique des contacts. La cible `y` indique s'il a souscrit au dépôt à terme.

| Caractéristique | Valeur |
|---|---|
| Nombre d'observations | 45 211 |
| Nombre de colonnes initiales | 17 |
| Format initial | CSV (séparateur `;`) |
| Variable cible | `y` (`yes` / `no`) → 1 / 0 |
| Taux de souscription | 11,7 % (classes déséquilibrées) |
| Features utilisées par le modèle | 20 (après `build_features`) |

Découpage utilisé au TP3 (stratifié, `SEED = 42`) :

| Jeu | Rôle | Clients | Part |
|---|---|---|---|
| Train | apprendre et régler les hyperparamètres | 27 126 | 60 % |
| Validation | choisir le seuil et le modèle | 9 042 | 20 % |
| Test | annoncer le résultat final | 9 043 | 20 % |

Les données restent locales dans `data/` et ne sont pas versionnées. Les tests utilisent un
échantillon de 2 000 clients commité dans `tests/data/bank_sample.csv`.

**Source officielle :** https://archive.ics.uci.edu/dataset/222/bank+marketing

---

## 4. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python 3.11 | Langage de programmation |
| uv | Environnement, dépendances, lancement des commandes |
| Pandas / NumPy | Manipulation des données et calculs |
| Pandera | Validation du contrat de données |
| PyArrow | Export au format Parquet |
| **scikit-learn** | Découpage, préparation des colonnes, 4 modèles, `GridSearchCV` |
| **MLflow** | Suivi des entraînements : paramètres, métriques, tags, modèles |
| **Ruff** | Linter et formateur du code |
| Pytest | Tests unitaires |
| Git / GitHub | Versions, branches, Pull Requests, revues, releases |

---

## 5. Structure principale du projet

```text
bank-marketing-mlops/
├── data/                      # local, non versionné
│   ├── bank-full.csv
│   └── features.parquet
├── docs/
│   ├── data_contract.md
│   └── comparaison.md         # TP3 : tableaux et réponses de comparaison
├── src/
│   └── mlops_projet/
│       ├── data/
│       │   ├── load.py
│       │   ├── schema.py
│       │   ├── check.py
│       │   └── split.py       # TP3 : train / validation / test
│       ├── features/
│       │   └── build.py
│       └── models/            # TP3
│           ├── pipeline.py    # préparation des colonnes + 4 modèles
│           ├── evaluate.py    # coût métier et meilleur seuil
│           ├── tuning.py      # recherche d'hyperparamètres
│           └── train.py       # entraînement suivi dans MLflow
├── tests/
│   ├── data/bank_sample.csv   # TP3 : échantillon de 2 000 clients
│   ├── conftest.py            # TP3 : fixture `jeu`
│   ├── test_load.py
│   ├── test_schema.py
│   ├── test_features.py
│   ├── test_pipeline.py       # TP3
│   ├── test_evaluate.py       # TP3
│   └── test_tuning.py         # TP3
├── mlflow.db, mlruns/         # local, ignorés par Git
├── .gitignore
├── .python-version
├── pyproject.toml             # dépendances + configuration Ruff
├── uv.lock
├── README_TP2.md
└── README_TP3.md
```

---

## 6. TP1 & TP2 — Socle du projet & Module d'ingestion et jeu de features

Le détail complet est dans [`README_TP2.md`](README_TP2.md). En résumé :

**TP1 — Socle du projet**

- Dépôt GitHub, structure Python et environnement uv.
- Fonction `load_bank_data()` et premiers tests : dataset de dimensions `(45211, 17)`.

**TP2 — Ingestion et features**

- **Contrat de données** (`docs/data_contract.md`, `schema.py` avec Pandera) : colonnes, types,
  catégories et intervalles vérifiés ; les données non conformes sont rejetées.
- **Commande de vérification** : `uv run python -m mlops_projet.data.check data/bank-full.csv`.
- **Features réutilisables** (`build_features`) : `deja_contacte`, `solde_negatif`,
  `nb_contacts_total`, `tranche_age`, plus `a_un_credit` ajoutée en exercice complémentaire.
- **Prévention des fuites** : `duration` (connue seulement après l'appel) est retirée.
- Résultat : 12 tests réussis, release `v0.2.0`.

---

## 7. TP3 — Du pipeline à MLflow

### Partie 1 — Données, modèles et hyperparamètres

**① Installation.** scikit-learn et MLflow ajoutés avec `uv add` ; `mlflow.db` et `mlruns/`
ajoutés au `.gitignore`, car ce sont des résultats et non du code.

**② Découpage** (`split.py`). `charger_et_decouper()` coupe en deux temps : 80 / 20 (test), puis
75 / 25 du reste (validation), ce qui donne 60 / 20 / 20. `stratify` garde 11,7 % de « oui » dans
chaque jeu.

```text
27126 9042 9043
0.117 0.117 0.117
```

**③ Préparation et modèles** (`pipeline.py`). Un `ColumnTransformer` prépare chaque groupe de
colonnes, puis un `Pipeline` enchaîne la préparation et le modèle :

| Groupe | Colonnes | Préparation |
|---|---|---|
| Numériques | 10 (dont `a_un_credit`) | `StandardScaler`, `RobustScaler` ou `MinMaxScaler` |
| Catégorielles | 9 | `OneHotEncoder(handle_unknown="ignore")` |
| Mois | `month` | `TargetEncoder` (taux de « oui » du mois, appris sans fuite) |

Modèles : `logreg` (régression logistique), `hgb` (gradient boosting), `rf` (forêt aléatoire),
`knn` (k plus proches voisins).

**④ Coût métier** (`evaluate.py`). `cout_metier` donne le coût d'une campagne ; `meilleur_seuil`
renvoie le seuil d'appel le moins cher.

**⑤ Hyperparamètres** (`tuning.py`). `GridSearchCV` sur le train seulement, PR AUC
(`average_precision`), `StratifiedKFold(3)`, pour les 4 modèles et les 3 normalisations (12 recherches).

**⑥ Comparaison.** Tableaux et réponses dans [`docs/comparaison.md`](docs/comparaison.md).

### Partie 2 — Qualité : Ruff et pytest

- **Ruff** configuré dans `pyproject.toml` (`line-length = 100`, règles `E, F, I, B, UP`) :
  `ruff check --fix` puis `ruff format` ; résultat `All checks passed!`.
- **Tests fournis** (`conftest.py`, `test_pipeline.py`) : 12 tests du pipeline sur un échantillon
  de 2 000 clients.
- **Nos tests** (`test_evaluate.py`, `test_tuning.py`) : coût métier, seuil invalide, meilleur
  seuil, noms des grilles, valeur de `C` trouvée.
- **Sabotages volontaires** pour vérifier que les tests protègent le code (voir section 8).
- Résultat : **N = 12** au départ, **36 passed** à la fin (N + 24).

### Partie 3 — Suivi et comparaison avec MLflow

`train.py` réutilise la partie 1 (découpage, recherche, seuil choisi en validation) et enregistre
chaque entraînement dans MLflow (`sqlite:///mlflow.db`, expérience `bank-marketing`) :

| Fonction MLflow | Ce qui est enregistré |
|---|---|
| `mlflow.log_params` | modèle, normalisation, seuil, seed, meilleurs hyperparamètres |
| `mlflow.log_metrics` | `cv_pr_auc`, `pr_auc` (test), `cout_val`, `cout_test` |
| `mlflow.set_tags` | empreinte md5 des données, état du dépôt Git (`git_dirty`) |
| `mlflow.sklearn.log_model` | le pipeline entraîné lui-même |

Les 4 modèles ont été entraînés en normalisation `standard` et comparés dans l'interface MLflow,
triés par `cout_val`.

---

## 8. Exercices complémentaires — À vous de réfléchir

Cette section rassemble les réponses à toutes les questions du TP3. Les questions que le TP demande
de traiter dans `docs/comparaison.md` y figurent aussi.

### Partie 1 — ② Que fait `stratify` ?

Seuls 11,7 % des clients ont souscrit. En coupant complètement au hasard, un jeu pourrait contenir
10 % de « oui » et un autre 13 % : le modèle apprendrait sur une proportion et serait évalué sur une
autre, et le seuil choisi en validation ne conviendrait plus au test. `stratify` coupe séparément
les « oui » et les « non », si bien que **chaque jeu garde exactement 11,7 %** de « oui » (vérifié :
0.117 dans les trois jeux). Au 2e découpage, on stratifie sur `y_temp`, la cible du jeu qu'on coupe.

### Partie 1 — ③ Pourquoi 46 colonnes et pas 19 ?

La préparation transforme les colonnes :

- les **9 colonnes numériques** restent 9 colonnes (simplement normalisées) ;
- les **9 colonnes catégorielles** deviennent **36 colonnes** : le `OneHotEncoder` crée une colonne
  0/1 par catégorie (12 métiers, 3 situations familiales, 4 niveaux d'études…) ;
- `month` devient **1 colonne** : son taux de « oui ».

9 + 36 + 1 = **46**. Avec notre colonne supplémentaire `a_un_credit`, nous obtenons
**`(45211, 47)`** : 10 numériques + 36 + 1.

### Partie 1 — ④ Que fait `cout_metier` ?

**En une phrase :** `cout_metier` calcule le coût d'une campagne où l'on appelle tous les clients
dont la probabilité dépasse le seuil : **5 € par appel**, plus **50 € par client qui aurait souscrit
mais qu'on n'a pas appelé** (vente manquée).

**Calcul à la main** : 4 clients, le 1er et le 3e ont souscrit, probas 0,9 ; 0,4 ; 0,2 ; 0,05, seuil 0,3.

| Client | Proba | A souscrit | Appelé (proba ≥ 0,3) ? | Coût |
|---|---|---|---|---|
| 1 | 0,9 | oui | oui | 5 € |
| 2 | 0,4 | non | oui | 5 € |
| 3 | 0,2 | oui | **non → manqué** | 50 € |
| 4 | 0,05 | non | non | 0 € |

Coût = 2 appels × 5 € + 1 manqué × 50 € = **60 €**.

`meilleur_seuil` parmi [0,5 ; 0,3 ; 0,1] : 0,5 → 1 appel + 1 manqué = 55 € ; 0,3 → 60 € ;
0,1 → 3 appels + 0 manqué = **15 €**. Résultat : **(0.1, 15.0)**. Contrôle obtenu : `60.0` puis
`(0.1, 15.0)`.

Une vente manquée coûte 10 fois plus cher qu'un appel : le meilleur seuil est donc bas, on préfère
appeler trop de clients plutôt que d'en rater.

### Partie 1 — ⑤ Résultats de la recherche d'hyperparamètres

| PR AUC (CV) | standard | robust | minmax | Meilleur réglage |
|---|---|---|---|---|
| logreg | 0.390 | 0.390 | 0.390 | `C=1` |
| hgb | **0.428** | **0.428** | **0.428** | `learning_rate=0.05`, `max_depth=None` |
| rf | 0.417 | 0.417 | 0.418 | `max_depth=None`, `min_samples_leaf=5` |
| knn | 0.332 | 0.317 | 0.345 | `n_neighbors=100` |

Avant d'ajouter `a_un_credit` au pipeline, nous obtenions exactement les valeurs du contrôle (sauf
rf : 0.416 au lieu de 0.417). L'écart actuel s'explique par cette colonne en plus ; les meilleurs
réglages restent les mêmes.

### Partie 1 — ⑥ Question 1 : quel modèle la normalisation change-t-elle ?

- **hgb et rf ne changent pas.** Les arbres découpent les données avec des **seuils** (« `balance`
  < 300 ») : normaliser déplace le seuil sans changer l'ordre des clients, donc les découpages sont
  identiques.
- **logreg ne change presque pas.** Elle multiplie chaque colonne par un **poids**, qui compense un
  changement d'échelle ; seule la régularisation y est un peu sensible.
- **knn change le plus** (0.317 → 0.345). Il repose sur des **distances** : la colonne qui garde
  les plus grandes valeurs domine le calcul.

### Partie 1 — ⑥ Question 2 : pourquoi knn est-il le moins bon avec RobustScaler ?

Pour `pdays`, 1er quartile = médiane = 3e quartile = **-1** (au moins 75 % des clients jamais
contactés), maximum = 871. RobustScaler divise par l'écart interquartile, qui vaut **0** ; pour
éviter la division par zéro, scikit-learn divise par 1. `pdays` n'est donc **pas mise à l'échelle**
et garde des valeurs jusqu'à environ 870 alors que les autres colonnes tournent autour de 0 : elle
écrase toutes les autres dans la distance de knn.

### Partie 1 — ⑥ Question 3 : le meilleur k est au bord de la grille, que faire ?

Le vrai optimum est peut-être au-delà de 100 : il faut **élargir la grille** et relancer, jusqu'à
ce que le meilleur k soit à l'intérieur. Nous l'avons testé (standard) : k = 100 → 0.332,
k = 200 → **0.333**, k = 400 → 0.329. L'optimum est vers 200, mais le gain est négligeable et knn
reste loin derrière les autres modèles.

### Partie 1 — ⑥ Question 4 : pourquoi chercher sur le train seulement ?

Le train sert à apprendre (hyperparamètres compris), la validation à choisir le modèle et le seuil,
le test à annoncer le résultat. Régler les hyperparamètres sur la validation ou le test ferait
entrer ces données dans la construction du modèle : c'est une **fuite de données**, et les scores
deviendraient trop optimistes pour de vrais nouveaux clients.

### Partie 2 — ① Une erreur trouvée par Ruff, et pourquoi elle pose problème

Ruff a relevé 6 erreurs :

- **5 × I001** (imports mal rangés) dans `load.py`, `split.py`, `build.py`, `test_features.py` et
  `test_load.py`, corrigées par `ruff check --fix` : les imports sont désormais groupés
  (bibliothèque standard, bibliothèques externes, projet), séparés par une ligne vide.
- **1 × E501 (ligne trop longue)** dans `split.py` : la ligne d'import faisait **108 caractères**
  pour une limite de 100. Une ligne trop longue oblige à défiler horizontalement, elle est coupée
  dans l'affichage d'une Pull Request et se relit mal : une erreur peut y passer inaperçue pendant
  la revue. Ruff l'a découpée sur plusieurs lignes en réorganisant l'import.

Aucune erreur n'a été masquée avec `# noqa`.

### Partie 2 — ② Que vérifient les 6 tests de `test_pipeline.py` ?

| Test | Ce qu'il vérifie | Ce qui casserait sans lui |
|---|---|---|
| `test_toutes_les_colonnes` | Chaque colonne de `build_features` est dans exactement un groupe | Une colonne oubliée serait ignorée sans aucun message |
| `test_proba_entre_0_et_1` | Les 4 modèles s'entraînent et donnent des probas entre 0 et 1 | Un modèle cassé fausserait le seuil et le coût métier |
| `test_normalisation_choisie` | Le nom de normalisation met bien le bon scaler dans le pipeline | On croirait comparer 3 normalisations en utilisant toujours la même |
| `test_deterministe` | Deux entraînements identiques donnent les mêmes probas | Les résultats changeraient à chaque lancement, rien ne serait reproductible |
| `test_categorie_inconnue` | Une catégorie jamais vue (`job="astronaut"`) ne fait pas planter la prédiction | En production, une nouvelle valeur ferait planter la prédiction |
| `test_noms_inconnus` | Un nom de modèle ou de normalisation inconnu lève une `ValueError` | Une faute de frappe passerait sans erreur claire |

**Ce que les tests nous ont appris.** À la première exécution, `test_toutes_les_colonnes` a échoué :
notre feature `a_un_credit` (TP2) n'était rangée dans aucun groupe, donc **le modèle l'ignorait sans
le dire**. Nous l'avons ajoutée aux colonnes numériques. Ce test a donc trouvé un vrai problème.

### Partie 2 — ③ Nos propres tests

- `test_evaluate.py` : coût aux seuils 0,5 → 55 € ; 0,4 → 60 € ; 0,3 → 60 € ; 0,1 → 15 € ;
  0,0 → 20 € (test paramétré) ; un seuil de 1,5 lève une `ValueError` ; `meilleur_seuil` renvoie
  `(0.1, 15.0)`.
- `test_tuning.py` : pour chaque modèle, les noms de sa grille sont acceptés par `set_params` ; le
  `C` trouvé par `rechercher("logreg", "standard", …)` fait partie de la grille.

### Partie 2 — ④ Vérifier que les tests protègent

| Sabotage | Test qui échoue | Pourquoi |
|---|---|---|
| `"month"` ajouté à la fin de `CATEGORIELLES` | `test_toutes_les_colonnes` | `month` est dans deux groupes : la liste ne correspond plus aux colonnes |
| `modele__n_neighbors` renommé `modele__k` | `test_noms_de_grille_acceptes[knn]` | `Invalid parameter 'k' for estimator KNeighborsClassifier` |
| `>=` remplacé par `>` dans `cout_metier` | **aucun** | voir ci-dessous |

**Pourquoi aucun test n'échoue au 3e sabotage ?** `>=` et `>` ne diffèrent que lorsqu'une proba est
**exactement égale** au seuil. Or aucun seuil testé (0,5 ; 0,3 ; 0,1 ; 0,0) n'est égal à une des
probas (0,9 ; 0,4 ; 0,2 ; 0,05) : le cas limite n'était jamais testé.

**Correction :** nous avons ajouté le cas **seuil 0,4 → 60 €** au test paramétré. Avec `>=`, le
client à 0,4 est appelé : 2 × 5 + 50 = 60 €. Avec `>`, il ne l'est pas : 5 + 50 = 55 €, et le test
échoue (`assert 55.0 == 60`). Résultat final : **36 passed**.

### Partie 3 — ③ Question 1 : quel modèle choisissons-nous, et pourquoi ?

| Modèle | seuil | cv_pr_auc | pr_auc (test) | cout_val | cout_test |
|---|---|---|---|---|---|
| **hgb** | 0.10 | **0.428** | **0.453** | **28 395 €** | **28 650 €** |
| rf | 0.15 | 0.417 | 0.444 | 29 560 € | 29 810 € |
| logreg | 0.10 | 0.390 | 0.407 | 32 185 € | 31 330 € |
| knn | 0.10 | 0.332 | 0.359 | 32 620 € | 33 120 € |

Nous choisissons **hgb** (`learning_rate=0.05`, `max_depth=None`, seuil 0.10). C'est le modèle le
moins cher en validation : **28 395 €**, soit 1 165 € de moins que rf et 3 790 € de moins que
logreg. Il a aussi la meilleure PR AUC, en validation croisée comme en test, et il n'est pas
sensible à la normalisation.

### Partie 3 — ③ Question 2 : pourquoi choisir sur `cout_val` et pas sur `cout_test` ?

Le test doit rester des données **jamais utilisées pour décider**, pour que le chiffre annoncé soit
honnête. Choisir d'après `cout_test` reviendrait à garder le modèle qui a eu de la chance sur ces
9 043 clients précis : le test deviendrait une seconde validation et le coût annoncé serait trop
optimiste. On **choisit** donc sur la validation (`cout_val`) et on **annonce** une seule fois
`cout_test` pour le modèle retenu : **28 650 €** pour hgb.

---

## 9. Installation et utilisation

### Prérequis

- Git
- Python 3.11
- uv

### Installer le projet

```bash
git clone https://github.com/aaron-ada91/bank-marketing-mlops.git
cd bank-marketing-mlops
uv sync
```

Placer ensuite `bank-full.csv` (source UCI ou ressources du cours) dans un dossier `data/` à la
racine. **Toutes les commandes se lancent depuis la racine du dépôt.**

### Données et features (TP2)

```bash
uv run python -m mlops_projet.data.check data/bank-full.csv   # vérifier le contrat
uv run python -m mlops_projet.features.build                  # générer data/features.parquet
```

### Qualité du code et tests

```bash
uv run ruff check src tests     # All checks passed!
uv run ruff format src tests
uv run pytest                   # 36 passed
```

### Recherche d'hyperparamètres

```bash
uv run python -m mlops_projet.models.tuning --model logreg --scaler standard
```

Modèles : `logreg`, `hgb`, `rf`, `knn` · normalisations : `standard`, `robust`, `minmax`.

### Entraînement suivi dans MLflow

```bash
for m in logreg hgb rf knn; do
  uv run python -m mlops_projet.models.train --model $m
done
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Ouvrir http://127.0.0.1:5001 › **Model training** › **bank-marketing** › **Columns** : ajouter
`cout_val`, `seuil`, `cv_pr_auc`, puis trier par `cout_val`.

---

## 10. Résultats finaux

### Tests unitaires

| Fichier | Tests réussis |
|---|---|
| `test_load.py` | 2 |
| `test_schema.py` | 5 |
| `test_features.py` | 5 |
| `test_pipeline.py` | 12 |
| `test_evaluate.py` | 7 |
| `test_tuning.py` | 5 |
| **Total** | **36** |

```text
==================== 36 passed ====================
All checks passed!
```

### Modèle retenu

| Élément | Valeur |
|---|---|
| Modèle | `HistGradientBoostingClassifier` (hgb) |
| Hyperparamètres | `learning_rate=0.05`, `max_depth=None` |
| Normalisation | standard (sans effet sur ce modèle) |
| Seuil d'appel | 0.10 |
| PR AUC (CV / test) | 0.428 / 0.453 |
| Coût en validation | 28 395 € |
| **Coût annoncé (test)** | **28 650 €** |

---

## 11. Écarts avec les contrôles du TP

| Contrôle | Attendu | Obtenu | Explication |
|---|---|---|---|
| Préparation des colonnes | `(45211, 46)` | `(45211, 47)` | colonne `a_un_credit` du TP2 en plus |
| PR AUC rf (avant `a_un_credit`) | 0.417 | 0.416 | version de scikit-learn, réglage identique |
| `cout_val` logreg / hgb / rf / knn | 32 165 / 28 800 / 29 655 / 32 290 € | 32 185 / 28 395 / 29 560 / 32 620 € | colonne `a_un_credit` en plus |

Dans tous les cas, **les meilleurs réglages, les seuils et le classement des modèles sont identiques**
à ceux du TP : les conclusions ne changent pas.

---

## 12. Perspectives d'amélioration

- **Intégration continue** : lancer Ruff et pytest automatiquement à chaque Pull Request (GitHub
  Actions), grâce à l'échantillon de test commité.
- **Modèle** : élargir les grilles (k de knn vers 200, plus de valeurs pour hgb), essayer d'autres
  modèles de boosting, et mesurer l'apport réel de chaque feature (dont `a_un_credit` et
  `nb_contacts_total`).
- **Coût métier** : affiner les coûts (5 € / 50 €) avec la banque et tester des seuils plus fins
  que le pas de 0,05.
- **MLflow** : enregistrer le modèle choisi dans le **Model Registry** et le versionner.
- **Déploiement** : servir le modèle via une API de prédiction réutilisant `build_features`, puis
  surveiller la dérive des données en production.

---

## 13. Conclusion

Le TP3 a transformé notre jeu de features en une chaîne d'entraînement complète et reproductible :
un découpage stratifié, un pipeline qui prépare les colonnes sans fuite de données, une recherche
d'hyperparamètres en validation croisée, un coût métier pour fixer le seuil, et un suivi de chaque
entraînement dans MLflow.

La comparaison des 4 modèles désigne **hgb** comme le meilleur choix : il réduit le coût de la
campagne à **28 650 €** sur le jeu de test, devant rf, logreg et knn. Les **36 tests** et Ruff
sécurisent ce code. Les sabotages ont montré que des tests bien écrits détectent les erreurs, à
condition de tester aussi les cas limites. Un test a d'ailleurs révélé que notre feature
`a_un_credit` était ignorée par le modèle.

Malgré la panne d'ordinateur d'un membre du binôme, toutes les étapes ont suivi le même processus :
une branche, une Pull Request relue et approuvée, puis un merge, ce qui garde un historique propre
pour la séance 4.

---

**ESIEE Paris — E4 Data Science & Intelligence Artificielle**

**Aaron ADA · Yassine AROUS**

**2026-2027**
