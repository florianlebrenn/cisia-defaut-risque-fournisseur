---
language: fr
library_name: sklearn
license: other
license_name: proprietary
metrics:
- average_precision
- roc_auc
tags:
- tabular-classification
- scikit-learn
- supplier-risk
co2_eq_emissions:
  emissions: 4.8254812062271716e-08
  source: CodeCarbon (estimation, mode cpu_load)
  training_type: final refit
  geographical_location: France
  hardware_used: arm64, 18 cœurs logiques, Darwin ; pas de GPU
model-index:
- name: risk_logistic_v1
  results:
  - task:
      type: tabular-classification
    dataset:
      name: Panel fournisseurs, test (1 000)
      type: gold_v2-test
    metrics:
    - type: average_precision
      value: 0.7435
    - type: roc_auc
      value: 0.8669
---

# Model Card for risk_logistic_v1

<!-- Provide a quick summary of what the model is/does. -->

Classe les fournisseurs du panel par probabilité de défaillance sur la période suivante, pour proposer à la direction achats les audits à mener en priorité à chaque revue de panel. Outil d'aide à la décision : l'acheteur décide.

## Model Details

### Model Description

<!-- Provide a longer summary of what this model is. -->

Régression logistique à pénalité L1 (`C` ≈ 0,070), sans pondération des classes, sur 17 variables connues à la revue et l'interaction santé financière × dépendance. Sa sortie est une probabilité **calibrée** (**mesuré**, section 9.4). La décision suit une règle qui voyage avec le modèle : les 330 premiers fournisseurs sur 5000 par perte attendue (probabilité × coût d'un fournisseur à risque manqué : 0,97 M€ en catégorie critique, 12,7 k€ ailleurs, **supposé**) sont audités, les 231 suivants (manuel) ou 924 (automatisé) reçoivent une surveillance renforcée.

- **Developed by:** LE BRENN Florian
- **Funded by [optional]:** Voltaïs Industries (entreprise fictive du cas d'usage), direction achats.
- **Shared by [optional]:** LE BRENN Florian
- **Model type:** Classification binaire sur données tabulaires (régression logistique L1).
- **Language(s) (NLP):** Documentation en français ; données en français.
- **License:** Propriétaire, usage interne (license `other`).
- **Finetuned from model [optional]:** Aucun : entraîné de zéro. Transfert de connaissances sans objet (données tabulaires propres au panel, aucun modèle pré-entraîné pertinent).

### Model Sources [optional]

<!-- Provide the basic links for the model. -->

- **Repository:** Dépôt privé `cisia_use_case_defaut_risque_fournisseur` (notebook, package, tests).
- **Paper [optional]:** Sans objet : pas de publication.
- **Demo [optional]:** API de scoring (Swagger, `/docs`) : appel réel en section 10 du notebook.

## Uses

<!-- Address questions around how the model is intended to be used, including the foreseeable users of the model and those affected by the model. -->

### Direct Use

<!-- This section is for the model use without fine-tuning or plugging into a larger ecosystem/app. -->

La direction achats et les acheteurs de Voltaïs, à chaque revue de panel : le modèle classe les 5 000 fournisseurs ; les premiers par perte attendue sont proposés à l'audit, chacun avec ses facteurs principaux (au moins trois). **Personnes affectées** : les fournisseurs (et, pour une TPE, son dirigeant), qui subissent un audit ou une surveillance ; les acheteurs, qui portent la décision.

### Downstream Use [optional]

<!-- This section is for the model use when fine-tuned for a task, or when plugged into a larger ecosystem/app -->

Servi par l'API de scoring (`/v1/score`, avec ses facteurs : sens et part, sans poids ; `/v1/model`, ses facteurs globaux et son carbone estimé) et le flux de scoring du panel, depuis le fichier embarqué dans l'image, empreinte vérifiée au chargement (la référence des facteurs aussi) ; même version que `risque_fournisseur_defaut@champion` au registre MLflow. Valide seulement avec les mêmes variables, le même catalogue de modalités (v1) et la même préparation ; tout changement de panel ou de source impose de réévaluer, puis de réentraîner.

### Out-of-Scope Use

<!-- This section addresses misuse, malicious use, and uses that the model will not work well for. -->

- **Dé-référencer, suspendre ou sanctionner un fournisseur sur son score.** Le score propose un
  ordre d'audit ; l'acheteur décide et motive. Parmi les 66 audits du test, 3 sont de fausses
  alertes, et la grande majorité des fournisseurs à risque n'est pas auditée (voir les limites).
- **Communiquer le score au fournisseur ou à des tiers** (banques, autres clients) : un score qui
  circule peut provoquer la défaillance qu'il prédit. On communique l'audit et ses motifs
  factuels.
- **Faire circuler le score sans sa règle.** La probabilité seule ne dit pas qui auditer : la
  règle est « les 330 premiers sur 5 000 par perte attendue, puis surveillance », dans les
  métadonnées.
- **Évaluer les acheteurs ou toute personne.** Le code acheteur est exclu des données dès le
  silver.
- **Appliquer le modèle à un autre panel, un autre secteur ou une autre période** : il répondra
  quand même, sans signaler qu'il est hors de son domaine (une seule extraction, au 30/06/2025).
- **Lire les facteurs comme des causes** : « réduire la dépendance d'un fournisseur réduit son
  risque » ne se déduit pas du modèle (importance n'est pas causalité).
- **Remplacer le suivi humain des signaux absents des données** (presse, alertes de paiement) : ce
  modèle ne voit que ce que contient la revue de panel.

## Bias, Risks, and Limitations

<!-- This section is meant to convey both technical and sociotechnical limitations. -->

- **Certains fournisseurs à risque sont invisibles pour le modèle.** Le fournisseur à risque d'une
  catégorie critique le plus mal classé (2 139ᵉ sur 4 000) n'avait aucun signal dans les données (note
  d'audit maximale, aucun litige). Le silence du modèle n'est pas une garantie (**mesuré**,
  section 9.7).
- **La plupart des fournisseurs à risque ne sont pas audités** : rappel 26,2 % aux 66 audits du
  test, borné par la capacité d'audit (plafond 27,5 % même pour un modèle parfait) ; la
  surveillance renforcée en couvre une partie (**mesuré**, section 9.9).
- **Équité par taille : critère violé en valeur ponctuelle, biais non démontré.** Avec la règle
  d'exploitation, la précision va de 68 % à 82 % selon la taille (écart de 13,9
  points pour un seuil de 10) ; un écart au moins aussi grand sort du hasard seul dans 36 %
  des tirages (**mesuré**, section 12.1). Le modèle seul tient le critère. Suivi en production
  (**à tester**).
- **Les euros dépendent des hypothèses** : coût d'un manqué, capacité d'audit, efficacité d'un
  audit (**supposé**, hypothèses H1 à H10 de la section 2) ; c'est l'ordre des règles qui est
  robuste, pas le montant.
- **Petit test** : précision aux 66 audits 0,955 [0,894 ; 1,000] ; l'intervalle est large parce que 66
  fournisseurs, c'est peu (**mesuré**).
- **La première variable est la dépendance à notre chiffre d'affaires** (23,9 % de l'impact)
  : la fiabilité de sa mesure conditionne le classement (**à tester**).

### Recommendations

<!-- This section is meant to convey recommendations with respect to the bias, risk, and technical limitations. -->

- Garder la décision humaine : l'audit est une vérification, jamais une sanction ; communiquer au
  fournisseur l'audit et ses motifs, pas le score.
- Lire chaque alerte avec ses facteurs principaux (au moins trois, jusqu'à 80 % de l'explication ;
  servis par l'API et la liste de la revue, sections 9.7 et 10) et les confronter à ce que
  l'acheteur sait.
- Suivre en production la précision des audits, l'équité par taille sur les audits cumulés (A3) et
  la dérive des variables ; réentraîner si le panel ou la conjoncture changent (phase 5,
  **à tester**).
- Vérifier la façon dont la dépendance au chiffre d'affaires est mesurée avant d'élargir l'usage.

## How to Get Started with the Model

Use the code below to get started with the model.

from risque_fournisseur.final import RISK, load_final
from risque_fournisseur.preparation import make_inputs

model, metadata = load_final(RISK)  # SHA-256 checked
risk = model.predict_proba(make_inputs(features))[:, 1]
rule = metadata["decision_rule"]  # who to audit: rank by expected loss

## Training Details

### Training Data

<!-- This should link to a Dataset Card, perhaps with a short stub of information on what the training data is all about as well as documentation related to data pre-processing or additional filtering. -->

Export gold `gold_v2` (empreintes dans les métadonnées) : 4000 fournisseurs du train, 24 % à risque ; découpage stratifié sur la cible et la taille, test de 1 000 fournisseurs mis de côté avant toute modélisation (section 8.3). Données d'une extraction unique au 30/06/2025.

### Training Procedure

<!-- This relates heavily to the Technical Specifications. Content here should link to that section when it is relevant to the training procedure. -->

#### Preprocessing [optional]

Verrou d'entrées (`make_inputs`) qui refuse les cibles, les deux colonnes constatées après la décision et les identifiants ; médiane et indicateur de case vide pour les numériques, standardisation ; taille en ordinal ; modalités figées par le catalogue v1. Retirées par mesure : quatre variables d'enrichissement (section 9.1) et trois leurres (couleur du logo, jour de référencement, région ; section 9.6).


#### Training Hyperparameters

- **Training regime:** Validation croisée sur cinq plis stockés ; grille de 40 réglages à budget déclaré ; choix par une règle écrite avant les résultats (le plus simple à moins d'un écart type du meilleur). PR-AUC en validation croisée : 0,730 ± 0,024 (**mesuré**, section 9.6). <!--fp32, fp16 mixed precision, bf16 mixed precision, bf16 non-mixed precision, fp16 non-mixed precision, fp8 mixed precision -->

#### Speeds, Sizes, Times [optional]

<!-- This section provides information about throughput, start/end time, checkpoint size if relevant, etc. -->

Réentraînement : 0,023 s ; scoring des 4 000 fournisseurs du train : 0,0053 s (**mesuré** par `make model-final`).

## Evaluation

<!-- This section describes the evaluation protocols and provides the results. -->

### Testing Data, Factors & Metrics

#### Testing Data

<!-- This should link to a Dataset Card if possible. -->

1 000 fournisseurs jamais vus, lus **une seule fois**, selon un protocole et un repère commités avant la lecture (plan 011).

#### Factors

<!-- These are the things the evaluation is disaggregating by, e.g., subpopulations or domains. -->

Taille du fournisseur (TPE, PME, ETI, GE), pays du siège, criticité.

#### Metrics

<!-- These are the evaluation metrics being used, ideally with a description of why. -->

PR-AUC (mesure principale ; hasard = prévalence, 0,24), ROC AUC (hasard 0,5), précision et rappel aux 66 audits du test (330 sur 5 000), avec intervalles de confiance à 95 % par bootstrap (2 000 tirages).

### Results

| Mesure | Validation croisée | Test |
|---|---|---|
| PR-AUC (hasard 0,24) | 0,730 ± 0,024 | 0,743 [0,690 ; 0,789] |
| ROC AUC (hasard 0,5) | 0,864 ± 0,012 | 0,867 [0,842 ; 0,891] |
| Précision aux audits | 0,921 ± 0,049 | 0,955 [0,894 ; 1,000] |

Sur le test : 63 fournisseurs à risque parmi les 66 premiers, contre 54 pour la meilleure règle simple (capacité de production seule) ; critères R1 à R4 tenus (**mesuré**, section 9.9).

#### Summary

Le test confirme la validation croisée : le modèle n'apprend pas par cœur, et il fait nettement mieux que la meilleure règle simple.

## Model Examination [optional]

<!-- Relevant interpretability work for the model goes here -->

SHAP (section 9.7) : sept variables portent 97 % de l'impact, aucune plus de 40 % (pas de soupçon de fuite) ; chaque fournisseur audité a trois facteurs lisibles. Permutation (section 9.6) : les trois leurres n'apportaient rien et ont été retirés. Tableau des versions et échecs : section 9.10.

## Environmental Impact

<!-- Total emissions (in grams of CO2eq) and additional considerations, such as electricity usage, go here. Edit the suggested text below accordingly -->

Carbon emissions can be estimated using the [Machine Learning Impact calculator](https://mlco2.github.io/impact#compute) presented in [Lacoste et al. (2019)](https://arxiv.org/abs/1910.09700).

- **Hardware Type:** arm64, 18 cœurs logiques, Darwin ; pas de GPU
- **Hours used:** 0,023 s pour le réentraînement final (**mesuré** par `make model-final`, dans les métadonnées)
- **Cloud Provider:** Aucun : poste local.
- **Compute Region:** France (mix électrique déclaré à CodeCarbon)
- **Carbon Emitted:** 0,048 µg CO₂ eq pour 0,0009 mWh, **estimés** et non mesurés : pas de capteur de puissance sur ce poste (puissance du processeur estimée par sa charge × une référence générique de 85 W) ; les grammes dépendent du mix déclaré. Périmètre : le seul réentraînement final ; ni la préparation des données, ni les recherches qui l'ont précédé (section 9.3 : environ 40 mg au total, ordre de grandeur), ni le scoring en production.

## Technical Specifications [optional]

### Model Architecture and Objective

Voir *Model Description* et *Training Hyperparameters*.

### Compute Infrastructure

Un poste de travail ; aucun GPU.

#### Hardware

Un processeur ordinaire : quelques millisecondes pour scorer le panel (section 9.3).

#### Software

Python, scikit-learn 1.9.1, pandas 3.1.0, numpy 2.5.4, joblib 1.6.0 ; graine 42.

## Citation [optional]

<!-- If there is a paper or blog post introducing the model, the APA and Bibtex information for that should go in this section. -->

**BibTeX:**

Sans objet.

**APA:**

Sans objet.

## Glossary [optional]

<!-- If relevant, include terms and calculations in this section that can help readers understand the model or model card. -->

**PR-AUC** : aire sous la courbe précision-rappel. **Perte attendue** : probabilité × coût d'un fournisseur à risque manqué. **Log-odds** : unité des contributions SHAP.

## More Information [optional]

Notebook, sections 8 à 12 ; plans 009 à 015 du dépôt.

## Model Card Authors [optional]

LE BRENN Florian. Card générée par `risque_fournisseur.model_card` pour le modèle `risk_logistic_v1`, fichier SHA-256 `fc3dc86482aba019…`, données `gold_v2`. Si l'empreinte du modèle livré diffère, la card est périmée : la régénérer (section 15.1 du notebook).

## Model Card Contact

LE BRENN Florian, via le dépôt public (onglet Issues)