# Défaut / risque fournisseur

Hiérarchiser un panel de 5 000 fournisseurs par risque de défaillance, pour envoyer chaque audit là où une
rupture coûterait le plus. Cas d'usage de la certification « Concevoir et implémenter une solution
d'intelligence artificielle », LE BRENN Florian, décembre 2026.

## Contenu

| Élément | Rôle |
|---|---|
| `cas_usage_risque_fournisseur.ipynb` | le notebook du cas d'usage, **déjà exécuté** : sorties, tableaux et figures sont conservés, il n'est pas nécessaire de le relancer |
| `support_soutenance.pdf` | le support de soutenance |
| `src/risque_fournisseur/` | le package Python complet appelé par le notebook (préparation des données, modèles, décision, API, flow) |
| `models/risk_logistic_v1/`, `models/delay_ridge_v1/` | les deux modèles sérialisés (risque de défaillance, délai de livraison), chacun avec sa fiche de métadonnées (empreinte, données, variables, versions) |
| `model_cards/` | les fiches des deux modèles (usage prévu et hors périmètre, données, métriques avec leur protocole, seuil de décision, équité, limites, carbone estimé), générées depuis les artefacts |
| `dataset/` | les jeux de données d'origine (fournisseurs, échantillon, référentiel des catégories) |
| `Makefile`, `predire.py`, `exemple_fournisseur.json` | les commandes pour essayer les modèles, et un fournisseur d'exemple |
| `pyproject.toml`, `uv.lock` | les bibliothèques et leurs versions exactes |
| `sources/` | les sources externes citées, dont `sources/siemens_true_cost_of_downtime_2024.pdf` (coût d'un arrêt de ligne) |
| `schemas/`, `captures/` | les schémas d'architecture et les captures de l'API (Swagger), de la supervision (Grafana), des alertes (Prometheus), du suivi des modèles (MLflow) et de l'application de retour d'audit, montrés dans le notebook et le support, en pleine résolution |
| `figures/` | les graphiques du notebook repris dans le support (séparation des variables, fuites, baselines, familles, carbone, courbes du test, coût selon les audits, délai, dérive) |

Chaque image du support porte une étiquette **« Fig. N · chemin »** : le chemin est celui du fichier dans ce dépôt (par exemple `schemas/02_architecture_globale.png`), pour l'ouvrir en pleine résolution.

## Modification après la remise

- **17/12/2026**, `support_soutenance.pdf`, page 1 seulement : le logo vertical de la couverture s'affichait
  mal dans Aperçu (macOS) et dans les lecteurs PDF mobiles ; il est désormais une image déjà découpée. Texte,
  chiffres et autres pages inchangés. Le support remis le 07/12/2026 reste dans l'historique de ce dépôt
  (commit `b2498c7`).

## Utiliser un modèle

Le fichier `model.joblib` contient la préparation des données et le modèle ; il s'appuie sur le package
`src/risque_fournisseur/`. Depuis la racine du dépôt, avec [uv](https://docs.astral.sh/uv/) :

| Commande | Effet |
|---|---|
| `make install` | installe le package et ses bibliothèques, aux versions exactes de `uv.lock` |
| `make predire` | risque de défaillance et délai de livraison du fournisseur d'exemple (`predire.py`) |
| `make risque` | le risque en détail : probabilité, criticité de la catégorie, perte attendue, empreinte du modèle |

Pour un autre fournisseur : `make predire FOURNISSEUR=mon_fournisseur.json`, avec les mêmes 17 variables
que `exemple_fournisseur.json` (variables préparées, pas les lignes brutes de `dataset/`). Résultat attendu
pour l'exemple : probabilité de défaillance 0,409, délai prévu 51,6 jours. Chaque modèle est chargé après
vérification de son empreinte.

## Sources

| Repère | Utilisé pour | Lien |
|---|---|---|
| Siemens, *The True Cost of Downtime 2024* (© Siemens AG 2024) | ordre de grandeur du coût d'une heure d'arrêt de ligne (hypothèses H2) | copie dans ce dépôt : `sources/siemens_true_cost_of_downtime_2024.pdf` · [PDF officiel](https://assets.new.siemens.com/siemens/assets/api/uuid:1b43afb5-2d07-47f7-9eb7-893fe7d0bc59/tcod-2024_original.pdf) · [copie archivée du 25/11/2026](https://web.archive.org/web/20261125184500/https://assets.new.siemens.com/siemens/assets/api/uuid:1b43afb5-2d07-47f7-9eb7-893fe7d0bc59/TCOD-2024_original.pdf) |

## La démarche, en une vue

Ce dépôt est la version légère d'un projet complet, conduit dans un dépôt de travail organisé ainsi :

```
Dépôt de travail (privé) : de la donnée brute au service supervisé
├── dataset/                  données fournies, jamais modifiées
├── migrations/               schéma de la base, versionné
├── src/risque_fournisseur/   le code, testé
│   ├── ingestion, silver/, gold/     chaîne bronze → silver → gold
│   ├── features, preparation         variables, préparation apprise dans chaque pli
│   ├── candidates, tuning, final     comparaison, réglage, modèles finals
│   ├── decision, fairness            règle d'audit par perte attendue, équité
│   └── api, flows/, drift            service de scoring, run annuel, dérive
├── tests/                    tests automatisés
├── notebooks/                le notebook rendu
├── models/, data/gold/       modèles et jeux d'entraînement versionnés
├── docker/                   API, base, suivi des expériences, supervision
├── .github/workflows/        intégration continue
├── docs/                     cadrage, préparation, architecture, supervision, model cards
└── plans/                    un plan écrit avant chaque étape structurante
```
