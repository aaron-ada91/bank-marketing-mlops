# Bank Marketing — MLOps

Projet académique réalisé dans le cadre du module DevOps / MLOps de quatrième année à ESIEE Paris.

**Année universitaire :** 2026-2027  
**Filière :** Data Science & Intelligence Artificielle  
**Séance :** TP4 — Registre de modèles et intégration continue (parties 1 et 2)

> Le compte rendu des séances 1 et 2 est conservé dans [`README_TP2.md`](README_TP2.md), celui de
> la séance 3 dans [`README_TP3.md`](README_TP3.md).

---

## 1. Auteurs

TP4 réalisé en binôme par :

- **Yassine AROUS** — rôle A
- **Aaron ADA** — rôle B

### Répartition du travail — TP4

Le TP prévoyait une répartition entre les deux rôles : dans la partie 1, A ajoute l'option
`--register` à `train.py` et B écrit `promote.py` ; dans la partie 2, A écrit le workflow de CI et
B adapte les tests pour qu'ils tournent sans `data/`. Les étapes « ensemble » ont été faites à deux,
et les Pull Requests ont été approuvées par l'autre membre avant le merge.

| Étape | Fichier(s) | Branche | Développement | Pull Request |
|---|---|---|---|---|
| P1 ① Inscrire les modèles au registre | `models/train.py` | `feat/model-registry` | Yassine AROUS | #19 |
| P1 ② Choisir champion et challenger | `models/promote.py` | `feat/model-registry` | Aaron ADA | #19 |
| P1 ③ Utiliser le champion, questions | `docs/comparaison.md` | `feat/model-registry` | ensemble | #19 |
| P2 ① Workflow de CI | `.github/workflows/ci.yml` | `ci/github-actions` | Yassine AROUS | #20 |
| P2 ② Tests sans `data/` | `tests/test_load.py`, `test_schema.py`, `test_features.py` | `ci/github-actions` | Aaron ADA | #21 |
| P2 ③ Règle sur `main`, PR cassée exprès | Settings › Rulesets, `data/split.py` | `test/casse` | ensemble | #22 |

La PR #19 a été ouverte par Yassine AROUS et approuvée par Aaron ADA ; la PR #21 a été ouverte par
Aaron ADA et approuvée par Yassine AROUS. La PR #22, cassée exprès, a été fermée sans merge.

---

## 2. Objectif du projet

Une banque portugaise mène des campagnes de télémarketing pour vendre un dépôt à terme. Appeler un
client coûte du temps et de l'argent, et seuls 11,7 % des clients souscrivent. L'objectif du projet
est de **prédire la probabilité qu'un client souscrive**, afin de n'appeler que les clients les plus
prometteurs et de **réduire le coût de la campagne**.

Au TP3, nous avons entraîné et comparé 4 modèles dans MLflow, et choisi le meilleur à la main. Le
TP4 industrialise ce choix et la vérification du code :

- un **registre de modèles** MLflow : les modèles retenus sont rangés sous un seul nom, avec un
  numéro de version fixe, et le modèle de production est désigné par l'étiquette **`@champion`** ;
- une **intégration continue** (GitHub Actions) : à chaque Pull Request, une machine neuve installe
  le projet, lance Ruff puis les tests, et **bloque le merge** tant que ce n'est pas vert.

---

## 3. Jeu de données

Le jeu de données est inchangé depuis le TP3 : **Bank Marketing** (UCI), 45 211 clients,
17 colonnes, cible `y` avec 11,7 % de « oui ». Le découpage stratifié 60 / 20 / 20
(`SEED = 42`) reste celui du TP3.

Les données restent locales dans `data/` et **ne sont pas versionnées**. Cela a une conséquence
directe au TP4 : sur la machine de GitHub, `data/bank-full.csv` n'existe pas (voir partie 2 ②).

**Source officielle :** https://archive.ics.uci.edu/dataset/222/bank+marketing

---

## 4. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python 3.11 | Langage de programmation |
| uv | Environnement, dépendances, lancement des commandes |
| Pandas / NumPy | Manipulation des données et calculs |
| Pandera | Validation du contrat de données |
| scikit-learn | Pipeline, 4 modèles, `GridSearchCV` |
| MLflow | Suivi des entraînements |
| **MLflow Model Registry** | Versions des modèles, alias `@champion` / `@challenger` |
| Ruff | Linter du code |
| Pytest | Tests unitaires |
| **GitHub Actions** | Intégration continue : Ruff et pytest à chaque PR |
| **GitHub Rulesets** | Règle sur `main` : PR relue et CI verte obligatoires |
| Git / GitHub | Versions, branches, Pull Requests, revues |

---

## 5. Structure principale du projet

```text
bank-marketing-mlops/
├── .github/
│   └── workflows/
│       └── ci.yml             # TP4 : intégration continue
├── data/                      # local, non versionné (absent sur GitHub)
│   └── bank-full.csv
├── docs/
│   ├── data_contract.md
│   └── comparaison.md         # TP3 + réponses TP4 partie 1
├── src/
│   └── mlops_projet/
│       ├── data/
│       │   ├── load.py
│       │   ├── schema.py
│       │   ├── check.py
│       │   └── split.py
│       ├── features/
│       │   └── build.py
│       └── models/
│           ├── pipeline.py
│           ├── evaluate.py
│           ├── tuning.py
│           ├── train.py       # TP4 : option --register
│           └── promote.py     # TP4 : pose @champion et @challenger
├── tests/
│   ├── data/bank_sample.csv
│   ├── conftest.py
│   ├── test_load.py           # TP4 : sauté sans data/
│   ├── test_schema.py         # TP4 : sauté sans data/
│   ├── test_features.py       # TP4 : sauté sans data/
│   ├── test_pipeline.py
│   ├── test_evaluate.py
│   └── test_tuning.py
├── mlflow.db, mlruns/         # local, ignorés par Git (contiennent le registre)
├── pyproject.toml
├── uv.lock
├── README_TP2.md
├── README_TP3.md
└── README_TP4.md
```

---

## 6. TP1 à TP3 — Rappel

Le détail est dans [`README_TP2.md`](README_TP2.md) et [`README_TP3.md`](README_TP3.md). En résumé :

- **TP1 — Socle du projet** : dépôt GitHub, structure Python, environnement uv, `load_bank_data()`.
- **TP2 — Ingestion et features** : contrat de données (Pandera), `build_features` (dont
  `a_un_credit`), retrait de `duration` pour éviter la fuite.
- **TP3 — Du pipeline à MLflow** : découpage stratifié, pipeline scikit-learn, 4 modèles et
  3 normalisations, recherche d'hyperparamètres, coût métier, Ruff et 36 tests, suivi MLflow.
  Modèle retenu : **hgb**, seuil 0.10, coût annoncé **28 650 €** sur le test.

---

## 7. TP4 — Registre de modèles et intégration continue

### Partie 1 — Le registre de modèles

**① Inscrire les modèles au registre** (`train.py`, rôle A). Quatre modifications :

| Modification | Rôle |
|---|---|
| `MODEL_NAME = "bank-marketing"` | le nom unique du modèle dans le registre |
| option `--register` | inscrire ou non le modèle entraîné |
| `if args.register and dirty: raise SystemExit(...)` | refuser d'inscrire un modèle venant d'un code non commité |
| tag `candidat` et `registered_model_name=MODEL_NAME if args.register else None` | marquer et inscrire les candidats |

Après le commit, les 4 modèles ont été inscrits :

| Version | Modèle | Run MLflow |
|---|---|---|
| 1 | logreg | `logreg-standard` |
| 2 | hgb | `hgb-standard` |
| 3 | rf | `rf-standard` |
| 4 | knn | `knn-standard` |

Contrôles : MLflow › Models › `bank-marketing` affiche **4 versions** ; après avoir modifié un
fichier sans le commiter, `--register` affiche bien
`Refusé : commitez d'abord avant --register.`

**② Choisir le champion et le challenger** (`promote.py`, rôle B). Le script lit les runs marqués
`candidat`, les trie par `cout_val` croissant (puis par date), prend le moins cher comme
**champion**, puis le meilleur **d'un autre type de modèle** comme **challenger**, et pose les
alias avec `MlflowClient().set_registered_model_alias`.

```text
@champion : version 2, hgb (28395 €)
@challenger : version 3, rf (29685 €)
```

**③ Utiliser le champion** (ensemble). Le modèle est chargé par son alias, sans numéro de version :

```python
mlflow.sklearn.load_model("models:/bank-marketing@champion")
```

La probabilité prédite pour le premier client est **0.0331** (contrôle du TP : 0.034).

### Partie 2 — La CI : GitHub vérifie chaque PR

**① Le workflow** (`.github/workflows/ci.yml`, rôle A). Il se lance à chaque Pull Request et à
chaque merge dans `main`, sur une machine Ubuntu neuve :

| Étape | Commande | Rôle |
|---|---|---|
| 1 | `actions/checkout@v4` | récupérer le code du dépôt |
| 2 | `astral-sh/setup-uv@v6` | installer uv |
| 3 | `uv sync` | installer Python et les dépendances de `uv.lock` |
| 4 | `uv run ruff check src tests` | le lint |
| 5 | `uv run pytest` | les tests |

**② Les tests sans `data/`** (rôle B). Les tests de la séance 2 lisent le vrai fichier
`data/bank-full.csv`, absent sur GitHub. Dans `test_load.py`, `test_schema.py` et
`test_features.py`, nous avons ajouté après les imports :

```python
pytestmark = pytest.mark.skipif(not DATA_PATH.exists(), reason="pas de data/ sur GitHub")
```

Simulation de GitHub en local (`data/` renommé en `data_cache/`, puis remis en place) :

```text
24 passed, 12 skipped
```

Les 12 tests sautés sont exactement ceux de la séance 2 (2 + 5 + 5) ; aucun `failed` ni `error`.

**③ Voir la CI travailler** (ensemble).

- **PR #21** : le check `CI / qualite (pull_request)` passe au vert en **18 s**.
- **Règle sur `main`** (Settings › Rulesets › `protect-main`) : PR obligatoire avec au moins une
  approbation, **Require status checks to pass** avec le check **`qualite`**, force push bloqué. La
  règle cible la branche par défaut (`main`).
- **PR cassée exprès (PR #22)** : `import os` ajouté en tête de `split.py`. La CI échoue à l'étape
  Ruff, le merge est bloqué, et la PR a été fermée sans être fusionnée.

---

## 8. Exercices complémentaires — À vous de réfléchir

Cette section rassemble les réponses à toutes les questions du TP4. Les deux questions de la
partie 1 figurent aussi dans `docs/comparaison.md`, comme le TP le demande.

### Partie 1 — ① Les trous de `train.py`

- `if args.register and dirty:` — un modèle candidat à la production doit pouvoir être relié à un
  commit précis. Si le dépôt contient des modifications non commitées (`dirty`), personne ne
  pourrait retrouver le code exact qui a produit ce modèle : on refuse donc de l'inscrire.
- `registered_model_name=MODEL_NAME if args.register else None` — avec `--register`, MLflow inscrit
  le modèle sous `bank-marketing` et lui donne une nouvelle version ; sans l'option, le modèle est
  seulement enregistré dans le run, comme au TP3.

### Partie 1 — ② Les trous de `promote.py`

- `order_by=["metrics.cout_val ASC", ...]` — on classe sur le coût en **validation**, comme au TP3 :
  le test ne sert jamais à choisir.
- `champion = runs.iloc[0]` — après le tri croissant, la première ligne est le modèle le moins cher.
- `client.set_registered_model_alias(MODEL_NAME, alias, version)` — pose l'étiquette `@champion`
  ou `@challenger` sur une version du registre (et la déplace si elle existait déjà).

### Partie 1 — ③ Question 1 : pourquoi l'API chargera-t-elle `@champion`, et non `version 2` ?

Le numéro de version ne bouge jamais : `version 2`, ce sera toujours ce hgb-là. Si l'API chargeait
`version 2` en dur, il faudrait modifier son code et la redéployer à chaque changement de modèle.
Avec `@champion`, l'API demande simplement « le modèle de production » : pour passer à un nouveau
modèle, ou revenir à l'ancien si le nouveau pose problème, on déplace l'étiquette dans le registre,
et le code de l'API ne change pas.

### Partie 1 — ③ Question 2 : pourquoi le challenger doit-il être un autre type de modèle ?

Le challenger est la roue de secours du champion. Un autre hgb (même algorithme, réglage un peu
différent) ferait à peu près les mêmes erreurs, sur les mêmes clients, et réagirait de la même
façon si les données changent : le jour où le champion se dégrade, il se dégraderait sans doute
avec lui. Un autre type de modèle (ici **rf** face à **hgb**) se trompe différemment : c'est un
vrai plan B, et comparer les deux apporte une information utile.

### Partie 2 — ① Les trous de `ci.yml`

Ce sont les trois commandes que nous lancions à la main depuis le TP3 : `uv sync` (installation à
partir de `uv.lock`), `uv run ruff check src tests` (lint) et `uv run pytest` (tests). La CI ne
fait rien de plus que nous : elle le fait **à chaque fois**, sur une machine neuve, sans oubli
possible.

### Partie 2 — ② Pourquoi sauter des tests plutôt que de commiter `data/` ?

`data/bank-full.csv` est volontairement hors de Git (`.gitignore`) : c'est une donnée, pas du code,
et elle est lourde. Sur GitHub, les tests qui la lisent planteraient et la CI serait toujours
rouge. `pytestmark = pytest.mark.skipif(...)` les **saute** uniquement quand le fichier est absent :
en local, les 36 tests passent ; sur GitHub, les 24 autres tests, qui utilisent l'échantillon
`tests/data/bank_sample.csv` commité, vérifient quand même le pipeline, le coût métier et la
recherche d'hyperparamètres.

Les lignes sont placées **après tous les imports** : sinon Ruff signale `E402` (import qui n'est
pas en haut du fichier). `grep -L pytestmark ...` n'affichant rien, aucun des trois fichiers n'a
été oublié.

### Partie 2 — ③ PR cassée exprès : quelle étape est rouge ?

C'est l'étape **`uv run ruff check src tests`**. Ruff trouve 2 erreurs dans `split.py`, toutes deux
dues à la ligne ajoutée :

- **F401** : `os` imported but unused ;
- **I001** : bloc d'imports mal rangé.

L'étape `uv run pytest` n'est même pas lancée : la CI s'arrête à la première étape en échec.

### Partie 2 — ③ Le bouton Merge est-il disponible ?

**Non.** Le check `qualite` est rouge et la règle sur `main` exige qu'il passe : GitHub affiche
« Merging is blocked » et le bouton de merge est grisé. Le code cassé ne peut donc plus entrer dans
`main`, même par oubli. La PR #22 a été fermée sans merge.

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

Placer ensuite `bank-full.csv` dans un dossier `data/` à la racine. **Toutes les commandes se
lancent depuis la racine du dépôt.**

### Qualité du code et tests

```bash
uv run ruff check src tests     # All checks passed!
uv run pytest                   # 36 passed (24 passed, 12 skipped sans data/)
```

### Inscrire les modèles au registre

Le dépôt doit être propre (`git status` vide), sinon `--register` refuse.

```bash
for m in logreg hgb rf knn; do
  uv run python -m mlops_projet.models.train --model $m --register
done
```

Sous Windows (PowerShell), lancer les 4 commandes une par une :

```bash
uv run python -m mlops_projet.models.train --model logreg --register
uv run python -m mlops_projet.models.train --model hgb --register
uv run python -m mlops_projet.models.train --model rf --register
uv run python -m mlops_projet.models.train --model knn --register
```

### Choisir le champion et le challenger

```bash
uv run python -m mlops_projet.models.promote
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Ouvrir http://127.0.0.1:5000 › **Models** › **bank-marketing** : les alias `@champion` et
`@challenger` apparaissent sur les versions 2 et 3.

### Intégration continue

Aucune commande : la CI se lance seule à chaque Pull Request et à chaque merge dans `main`.
Résultats dans l'onglet **Actions** du dépôt et en bas de chaque PR.

---

## 10. Résultats finaux

### Registre de modèles

| Alias | Version | Modèle | `cout_val` |
|---|---|---|---|
| **@champion** | 2 | hgb | **28 395 €** |
| @challenger | 3 | rf | 29 685 € |

### Tests et CI

| Environnement | Ruff | pytest |
|---|---|---|
| Local (avec `data/`) | All checks passed! | 36 passed |
| Local sans `data/` / GitHub | All checks passed! | 24 passed, 12 skipped |
| PR #21 | ✓ `CI / qualite` en 18 s | ✓ |
| PR #22 (cassée exprès) | ✗ F401, I001 | non lancé |

---

## 11. Écarts avec les contrôles du TP

| Contrôle | Attendu | Obtenu | Explication |
|---|---|---|---|
| `promote.py` champion | hgb, version 2, 28 800 € | hgb, version 2, 28 395 € | colonne `a_un_credit` en plus (comme au TP3) |
| `promote.py` challenger | rf, version 3, 29 655 € | rf, version 3, 29 685 € | idem |
| Probabilité du champion | 0.034 | 0.0331 | idem |

Les versions, le champion, le challenger et le classement sont **identiques** à ceux du TP.

**Adaptations pratiques :**

- **Deux machines.** `mlflow.db` est ignoré par Git : le registre n'existe que sur la machine où
  les modèles ont été inscrits. Les inscriptions, `promote.py` et le chargement du champion ont
  donc été lancés sur la machine de Yassine AROUS ; `promote.py` a été écrit et poussé par Aaron
  ADA, puis récupéré avec `git pull`.
- **Windows / PowerShell.** La boucle `for` et la création du fichier par `cat <<'EOF'` sont des
  commandes bash : sous PowerShell, les 4 inscriptions ont été lancées une par une et `ci.yml` a
  été créé dans l'éditeur.
- **Deux PR pour la partie 2.** Le workflow (PR #20) et les tests (PR #21) ont été fusionnés
  séparément au lieu d'un seul commit commun.

---

## 12. Perspectives d'amélioration

- **Partie 3 du TP4** : à compléter dans ce compte rendu une fois réalisée.
- **Registre partagé** : utiliser un serveur MLflow commun au lieu d'un `mlflow.db` local, pour que
  les deux membres voient le même registre.
- **Promotion contrôlée** : ne déplacer `@champion` que si le nouveau modèle bat l'ancien sur la
  validation, et garder une trace de chaque changement d'alias.
- **CI plus complète** : ajouter `ruff format --check`, mettre en cache les dépendances uv, et
  mettre à jour les actions (`checkout`, `setup-uv`) signalées comme utilisant Node.js 20.
- **Déploiement** (séance 5) : une API qui charge `models:/bank-marketing@champion` et réutilise
  `build_features`.

---

## 13. Conclusion

Le TP4 a automatisé deux choix que nous faisions à la main au TP3. Le **registre MLflow** répond à
la question « quel modèle est en production ? » : les 4 modèles sont versionnés, **hgb** est
`@champion` et **rf** est `@challenger`, et le code qui charge le modèle n'aura jamais besoin de
changer. La **CI GitHub Actions** répond à la question « ce code peut-il entrer dans `main` ? » :
Ruff et les tests tournent à chaque Pull Request sur une machine neuve, et la règle sur `main`
bloque le merge tant que ce n'est pas vert, comme l'a montré la PR cassée exprès.

Le travail s'est fait en binôme sur deux machines (macOS et Windows), en suivant toujours le même
processus : une branche, une Pull Request approuvée par l'autre membre, puis un merge.

---

**ESIEE Paris — E4 Data Science & Intelligence Artificielle**

**Aaron ADA · Yassine AROUS**

**2026-2027**
