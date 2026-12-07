---
language: fr
library_name: sklearn
license: other
license_name: proprietary
metrics:
- mae
- r_squared
tags:
- tabular-regression
- scikit-learn
- supplier-risk
co2_eq_emissions:
  emissions: 3.5350266208018495e-08
  source: CodeCarbon (estimation, mode cpu_load)
  training_type: final refit
  geographical_location: France
  hardware_used: arm64, 18 cœurs logiques, Darwin ; pas de GPU
model-index:
- name: delay_ridge_v1
  results:
  - task:
      type: tabular-regression
    dataset:
      name: Panel fournisseurs, test (1 000)
      type: gold_v2-test
    metrics:
    - type: mae
      value: 12.2243
    - type: r_squared
      value: 0.4999
---

# Model Card for delay_ridge_v1

<!-- Provide a quick summary of what the model is/does. -->

Estime le délai de livraison moyen attendu d'un fournisseur sur la période suivante, en jours, pour repérer les fournisseurs lents et préparer les stocks de sécurité.

## Model Details

### Model Description

<!-- Provide a longer summary of what this model is. -->

Régression ridge (`alpha` ≈ 12,7) sur 17 variables connues à la revue ; prévisions bornées à [1 ; 120] jours. Un modèle séparé de celui du risque, avec ses propres poids.

- **Developed by:** LE BRENN Florian
- **Funded by [optional]:** Voltaïs Industries (entreprise fictive du cas d'usage), direction achats.
- **Shared by [optional]:** LE BRENN Florian
- **Model type:** Régression sur données tabulaires (ridge, sortie bornée).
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

Les acheteurs et la logistique de Voltaïs : un ordre de grandeur du délai et un classement des fournisseurs par délai attendu. **Personnes affectées** : les fournisseurs, dont le délai estimé peut peser sur les volumes confiés.

### Downstream Use [optional]

<!-- This section is for the model use when fine-tuned for a task, or when plugged into a larger ecosystem/app -->

Servi par l'API de scoring (`/v1/score`, bloc `delivery_delay` : délai arrondi au jour, erreur typique, bornes, avertissement) depuis le fichier embarqué dans l'image, empreinte vérifiée au chargement ; même version que `risque_fournisseur_delai@champion` au registre MLflow. Pas dans le flux de scoring du panel. Mêmes conditions de validité que le modèle de risque.

### Out-of-Scope Use

<!-- This section addresses misuse, malicious use, and uses that the model will not work well for. -->

- **Fixer seul le stock de sécurité d'un fournisseur au jour près** : l'erreur moyenne est de
  12,2 jours, et les délais longs sont sous-estimés d'environ −20,7 jours.
- **Prévoir le délai d'une commande précise** : le modèle estime un délai moyen sur la période.
- **Utiliser l'estimation comme variable du modèle de risque**, ou le risque comme variable du
  délai : les deux modèles sont séparés par construction.
- **Appliquer le modèle hors du panel, de la période ou des bornes** (1 à 120 jours) : il répondra
  quand même.
- **Lire les coefficients comme des causes.**

## Bias, Risks, and Limitations

<!-- This section is meant to convey both technical and sociotechnical limitations. -->

- **Les délais longs sont fortement sous-estimés** : au-delà de 60 jours observés, l'erreur
  moyenne est de −20,7 jours (prévu − observé) sur le test (**mesuré**, section 9.9). Le
  modèle tire les délais vers la moyenne : il **classe** les fournisseurs par délai mieux qu'il ne
  prévoit le nombre de jours.
- **La moitié de la variance reste inexpliquée** (R² 0,50 sur le test) : le délai dépend
  d'informations absentes des données (distance de l'usine, mode de transport, stocks).
- **9 % des délais observés valent exactement 1 jour** : vrai délai ou valeur bornée, la question
  reste ouverte (ambiguïté A14) ; les prévisions sont bornées à [1 ; 120] jours.
- **Les retards passés portent l'essentiel** : seuls, ils font 13,31 jours d'erreur sur le
  test ; le modèle gagne 1,1 jour.

### Recommendations

<!-- This section is meant to convey recommendations with respect to the bias, risk, and technical limitations. -->

Utiliser l'estimation pour classer et repérer les fournisseurs lents, puis vérifier avec l'acheteur ; enrichir les données (lieu de l'usine, délai contractuel) avant d'en attendre une prévision au jour près (**à tester**).

## How to Get Started with the Model

Use the code below to get started with the model.

from risque_fournisseur.final import DELAY, load_final
from risque_fournisseur.preparation import make_inputs

model, metadata = load_final(DELAY)  # SHA-256 checked
days = model.predict(make_inputs(features))  # within metadata["bounds_days"]

## Training Details

### Training Data

<!-- This should link to a Dataset Card, perhaps with a short stub of information on what the training data is all about as well as documentation related to data pre-processing or additional filtering. -->

Export gold `gold_v2` : 4000 fournisseurs du train, mêmes plis et même découpage que le modèle de risque.

### Training Procedure

<!-- This relates heavily to the Technical Specifications. Content here should link to that section when it is relevant to the training procedure. -->

#### Preprocessing [optional]

Même verrou d'entrées que le modèle de risque (cibles, fuites et identifiants refusés) ; neuf variables retirées par la même règle, lue sur l'erreur en jours (section 9.8).


#### Training Hyperparameters

- **Training regime:** Validation croisée sur cinq plis stockés ; grille de 20 pénalités ; choix par la règle du plus simple à moins d'un écart type. MAE en validation croisée : 11,86 ± 0,37 jours (**mesuré**, section 9.8). <!--fp32, fp16 mixed precision, bf16 mixed precision, bf16 non-mixed precision, fp16 non-mixed precision, fp8 mixed precision -->

#### Speeds, Sizes, Times [optional]

<!-- This section provides information about throughput, start/end time, checkpoint size if relevant, etc. -->

Réentraînement : 0,010 s ; scoring des 4 000 fournisseurs du train : 0,0040 s (**mesuré** par `make model-final`).

## Evaluation

<!-- This section describes the evaluation protocols and provides the results. -->

### Testing Data, Factors & Metrics

#### Testing Data

<!-- This should link to a Dataset Card if possible. -->

Les mêmes 1 000 fournisseurs que le modèle de risque, lus une seule fois (repère commité avant la lecture, plan 013).

#### Factors

<!-- These are the things the evaluation is disaggregating by, e.g., subpopulations or domains. -->

Tranche de délai observé (1–15 à 61–120 jours).

#### Metrics

<!-- These are the evaluation metrics being used, ideally with a description of why. -->

MAE et RMSE en jours, R² ; intervalles à 95 % par bootstrap.

### Results

| Mesure | Validation croisée | Test |
|---|---|---|
| MAE (jours) | 11,86 ± 0,37 | 12,22 [11,65 ; 12,81] |
| R² | 0,507 ± 0,020 | 0,50 [0,46 ; 0,54] |

Repères sur le test : médiane pour tous 17,75 jours, retards passés seuls 13,31 (**mesuré**, section 9.9).

#### Summary

Un outil de classement des délais, pas une prévision au jour près.

## Model Examination [optional]

<!-- Relevant interpretability work for the model goes here -->

Erreur par tranche de délai : section 9.9 ; versions : section 9.10.

## Environmental Impact

<!-- Total emissions (in grams of CO2eq) and additional considerations, such as electricity usage, go here. Edit the suggested text below accordingly -->

Carbon emissions can be estimated using the [Machine Learning Impact calculator](https://mlco2.github.io/impact#compute) presented in [Lacoste et al. (2019)](https://arxiv.org/abs/1910.09700).

- **Hardware Type:** arm64, 18 cœurs logiques, Darwin ; pas de GPU
- **Hours used:** 0,010 s pour le réentraînement final (**mesuré** par `make model-final`, dans les métadonnées)
- **Cloud Provider:** Aucun : poste local.
- **Compute Region:** France (mix électrique déclaré à CodeCarbon)
- **Carbon Emitted:** 0,035 µg CO₂ eq pour 0,0006 mWh, **estimés** et non mesurés : pas de capteur de puissance sur ce poste (puissance du processeur estimée par sa charge × une référence générique de 85 W) ; les grammes dépendent du mix déclaré. Périmètre : le seul réentraînement final ; ni la préparation des données, ni les recherches qui l'ont précédé (section 9.3 : environ 40 mg au total, ordre de grandeur), ni le scoring en production.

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

**MAE** : erreur absolue moyenne, en jours. **R²** : part de la variance expliquée.

## More Information [optional]

Notebook, sections 9.8 à 9.11 ; plan 013 du dépôt.

## Model Card Authors [optional]

LE BRENN Florian. Card générée par `risque_fournisseur.model_card` pour le modèle `delay_ridge_v1`, fichier SHA-256 `a9b55ce3b027da2a…`, données `gold_v2`. Si l'empreinte du modèle livré diffère, la card est périmée : la régénérer (section 15.1 du notebook).

## Model Card Contact

LE BRENN Florian, via le dépôt public (onglet Issues)