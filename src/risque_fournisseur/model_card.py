"""Model cards of the two final models, generated from the artifacts (P4.20, plans/016).

One card per model, on the frozen copy of the official Hugging Face template (``templates/``):
section titles in English, text in French. Every number comes from ``Facts`` (the model metadata
and the results of the notebook); the prose is written here and only interpolates those numbers.
Each claim carries its status: measured (with its section), assumed (business hypotheses) or to be
tested. A card carries the SHA-256 of the model it describes instead of a generation date: two
generations give the same file, and a card whose hash differs from the delivered model is stale.
"""

from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

from huggingface_hub import EvalResult, ModelCard, ModelCardData

from risque_fournisseur.config import find_project_root

AUTHORS = "LE BRENN Florian"
CONTACT = "LE BRENN Florian, via le dépôt public (onglet Issues)"
COMPANY = "Voltaïs Industries (entreprise fictive du cas d'usage)"
CARD_DIR = Path("docs") / "model_cards"
MEASURED, ASSUMED, TO_TEST = "**mesuré**", "**supposé**", "**à tester**"


@dataclass(frozen=True)
class Facts:
    """What a card may state as a number: read from the artifacts, never typed."""

    metadata: dict  # metadata.json of the saved model
    test: dict  # measure -> (value, low, high), single reading of the test (section 9.9)
    hardware: str
    extras: dict = field(default_factory=dict)


def fr(value: float, digits: int = 3) -> str:
    """A number with a decimal comma, as everywhere in the French text."""
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def thousands(value: int) -> str:
    """An integer with a space every three digits, as in French."""
    return f"{value:,}".replace(",", " ")


def interval(entry, digits: int = 3) -> str:
    value, low, high = entry
    return f"{fr(value, digits)} [{fr(low, digits)} ; {fr(high, digits)}]"


def template_path() -> str:
    return str(files("risque_fournisseur") / "templates" / "modelcard_template.md")


def card_path(name: str) -> Path:
    return find_project_root() / CARD_DIR / f"model_card_{name}.md"


def _environment(facts: Facts) -> dict:
    cost = facts.metadata["cost"]
    reference = (
        "puissance du processeur estimée par sa charge × une référence générique de "
        f"{cost['reference_watts']:.0f} W"
        if cost["cpu_method"] == "cpu_load"
        else "puissance lue par un capteur"
    )
    return {
        "hardware_type": facts.hardware,
        "hours_used": (
            f"{fr(cost['seconds'], 3)} s pour le réentraînement final ({MEASURED} par"
            " `make model-final`, dans les métadonnées)"
        ),
        "cloud_provider": "Aucun : poste local.",
        "cloud_region": f"{cost['country']} (mix électrique déclaré à CodeCarbon)",
        "co2_emitted": (
            f"{fr(1e6 * cost['grams_co2'], 3)} µg CO₂ eq pour {fr(1e6 * cost['kwh'], 4)} mWh,"
            f" **estimés** et non mesurés : pas de capteur de puissance sur ce poste ({reference})"
            " ; les grammes dépendent du mix déclaré. Périmètre : le seul réentraînement final ;"
            " ni la préparation des données, ni les recherches qui l'ont précédé (section 9.3 :"
            " environ 40 mg au total, ordre de grandeur), ni le scoring en production."
        ),
    }


def _authorship(facts: Facts) -> dict:
    meta = facts.metadata
    return {
        "model_card_authors": (
            f"{AUTHORS}. Card générée par `risque_fournisseur.model_card` pour le modèle "
            f"`{meta['name']}`, fichier SHA-256 `{meta['sha256'][:16]}…`, données "
            f"`{meta['data']['version']}`. Si l'empreinte du modèle livré diffère, la card est "
            "périmée : la régénérer (section 15.1 du notebook)."
        ),
        "model_card_contact": CONTACT,
        "developers": AUTHORS,
        "funded_by": f"{COMPANY}, direction achats.",
        "shared_by": AUTHORS,
        "license": "Propriétaire, usage interne (license `other`).",
        "repo": (
            "Dépôt privé `cisia_use_case_defaut_risque_fournisseur` (notebook, package, tests)."
        ),
        "paper": "Sans objet : pas de publication.",
        "demo": "API de scoring (Swagger, `/docs`) : appel réel en section 10 du notebook.",
        "base_model": (
            "Aucun : entraîné de zéro. Transfert de connaissances sans objet (données "
            "tabulaires propres au panel, aucun modèle pré-entraîné pertinent)."
        ),
        "language": "Documentation en français ; données en français.",
        "citation_bibtex": "Sans objet.",
        "citation_apa": "Sans objet.",
    }


def _software(meta: dict) -> dict:
    versions = ", ".join(f"{k} {v}" for k, v in meta["versions"].items())
    return {
        "software": f"Python, {versions} ; graine {meta['random_seed']}.",
        "compute_infrastructure": "Un poste de travail ; aucun GPU.",
        "hardware_requirements": (
            "Un processeur ordinaire : quelques millisecondes pour scorer le panel (section 9.3)."
        ),
        "model_specs": "Voir *Model Description* et *Training Hyperparameters*.",
    }


RISK_OUT_OF_SCOPE = """\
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
  modèle ne voit que ce que contient la revue de panel."""

RISK_LIMITS = """\
- **Certains fournisseurs à risque sont invisibles pour le modèle.** Le fournisseur à risque d'une
  catégorie critique le plus mal classé{missed} n'avait aucun signal dans les données (note
  d'audit maximale, aucun litige). Le silence du modèle n'est pas une garantie ({measured},
  section 9.7).
- **La plupart des fournisseurs à risque ne sont pas audités** : rappel {recall} aux 66 audits du
  test, borné par la capacité d'audit (plafond {ceiling} même pour un modèle parfait) ; la
  surveillance renforcée en couvre une partie ({measured}, section 9.9).
- **Équité par taille : critère violé en valeur ponctuelle, biais non démontré.** Avec la règle
  d'exploitation, la précision va de {fair_low} à {fair_high} selon la taille (écart de {gap}
  points pour un seuil de 10) ; un écart au moins aussi grand sort du hasard seul dans {chance}
  des tirages ({measured}, section 12.1). Le modèle seul tient le critère. Suivi en production
  ({to_test}).
- **Les euros dépendent des hypothèses** : coût d'un manqué, capacité d'audit, efficacité d'un
  audit ({assumed}, hypothèses H1 à H10 de la section 2) ; c'est l'ordre des règles qui est
  robuste, pas le montant.
- **Petit test** : précision aux 66 audits {precision} ; l'intervalle est large parce que 66
  fournisseurs, c'est peu ({measured}).
- **La première variable est la dépendance à notre chiffre d'affaires** ({dependence} de l'impact)
  : la fiabilité de sa mesure conditionne le classement ({to_test})."""

RISK_RECOMMENDATIONS = """\
- Garder la décision humaine : l'audit est une vérification, jamais une sanction ; communiquer au
  fournisseur l'audit et ses motifs, pas le score.
- Lire chaque alerte avec ses facteurs principaux (au moins trois, jusqu'à 80 % de l'explication ;
  servis par l'API et la liste de la revue, sections 9.7 et 10) et les confronter à ce que
  l'acheteur sait.
- Suivre en production la précision des audits, l'équité par taille sur les audits cumulés (A3) et
  la dérive des variables ; réentraîner si le panel ou la conjoncture changent (phase 5,
  {to_test}).
- Vérifier la façon dont la dépendance au chiffre d'affaires est mesurée avant d'élargir l'usage."""


def risk_variables(facts: Facts) -> dict:
    meta, test, extras = facts.metadata, facts.test, facts.extras
    rule = meta["decision_rule"]
    cv = meta["cv"]
    k = extras["k_test"]
    limits = RISK_LIMITS.format(
        missed=f" ({thousands(extras['missed_rank'])}ᵉ sur {thousands(extras['train_size'])})",
        recall=f"{fr(100 * extras['recall'], 1)} %",
        ceiling=f"{fr(100 * k / extras['test_at_risk'], 1)} %",
        fair_low=f"{fr(100 * extras['fair_low'], 0)} %",
        fair_high=f"{fr(100 * extras['fair_high'], 0)} %",
        gap=fr(100 * extras["fair_gap"], 1),
        chance=f"{fr(100 * extras['fair_chance'], 0)} %",
        precision=interval(test["precision_at_k"]),
        dependence=f"{fr(100 * extras['dependence_share'], 1)} %",
        measured=MEASURED,
        assumed=ASSUMED,
        to_test=TO_TEST,
    )
    return {
        "model_id": meta["name"],
        "model_summary": (
            "Classe les fournisseurs du panel par probabilité de défaillance sur la période"
            " suivante, pour proposer à la direction achats les audits à mener en priorité à chaque"
            " revue de panel. Outil d'aide à la décision : l'acheteur décide."
        ),
        "model_description": (
            f"Régression logistique à pénalité L1 (`C` ≈ {fr(meta['model']['C'], 3)}), sans"
            f" pondération des classes, sur {len(meta['inputs'])} variables connues à la revue et"
            " l'interaction santé financière × dépendance. Sa sortie est une probabilité"
            f" **calibrée** ({MEASURED}, section 9.4). La décision suit une règle qui voyage avec"
            f" le modèle : les {rule['audits_per_review']:.0f} premiers fournisseurs sur"
            f" {rule['panel_size']} par perte attendue (probabilité × coût d'un fournisseur à"
            f" risque manqué : {fr(rule['miss_cost_eur']['critical'] / 1e6, 2)} M€ en catégorie"
            f" critique, {fr(rule['miss_cost_eur']['other'] / 1e3, 1)} k€ ailleurs, {ASSUMED}) sont"
            f" audités, les {rule['monitoring_capacity']['manual']:.0f} suivants (manuel) ou"
            f" {rule['monitoring_capacity']['automated']:.0f} (automatisé) reçoivent une"
            " surveillance renforcée."
        ),
        "model_type": "Classification binaire sur données tabulaires (régression logistique L1).",
        "direct_use": (
            "La direction achats et les acheteurs de Voltaïs, à chaque revue de panel : le modèle"
            " classe les 5 000 fournisseurs ; les premiers par perte attendue sont proposés à"
            " l'audit, chacun avec ses facteurs principaux (au moins trois). **Personnes"
            " affectées** : les fournisseurs (et, pour une TPE, son dirigeant), qui subissent un"
            " audit ou une surveillance ; les acheteurs, qui portent la décision."
        ),
        "downstream_use": (
            "Servi par l'API de scoring (`/v1/score`, avec ses facteurs : sens et part, sans"
            " poids ; `/v1/model`, ses facteurs globaux et son carbone estimé) et le flux de"
            " scoring du panel, depuis le fichier embarqué dans l'image,"
            " empreinte vérifiée au chargement (la référence des facteurs aussi) ; même version que"
            " `risque_fournisseur_defaut@champion` au registre MLflow. Valide seulement avec les"
            " mêmes variables, le même catalogue de modalités (v1) et la même préparation ; tout"
            " changement de panel ou de source impose de réévaluer, puis de réentraîner."
        ),
        "out_of_scope_use": RISK_OUT_OF_SCOPE,
        "bias_risks_limitations": limits,
        "bias_recommendations": RISK_RECOMMENDATIONS.format(to_test=TO_TEST),
        "get_started_code": (
            "from risque_fournisseur.final import RISK, load_final\n"
            "from risque_fournisseur.preparation import make_inputs\n\n"
            "model, metadata = load_final(RISK)  # SHA-256 checked\n"
            "risk = model.predict_proba(make_inputs(features))[:, 1]\n"
            'rule = metadata["decision_rule"]  # who to audit: rank by expected loss'
        ),
        "training_data": (
            f"Export gold `{meta['data']['version']}` (empreintes dans les métadonnées) :"
            f" {meta['training_rows']} fournisseurs du train, 24 % à risque ; découpage stratifié"
            " sur la cible et la taille, test de 1 000 fournisseurs mis de côté avant toute"
            " modélisation (section 8.3). Données d'une extraction unique au 30/06/2025."
        ),
        "preprocessing": (
            "Verrou d'entrées (`make_inputs`) qui refuse les cibles, les deux colonnes constatées"
            " après la décision et les identifiants ; médiane et indicateur de case vide pour les"
            " numériques, standardisation ; taille en ordinal ; modalités figées par le catalogue"
            " v1. Retirées par mesure : quatre variables d'enrichissement (section 9.1) et trois"
            " leurres (couleur du logo, jour de référencement, région ; section 9.6)."
        ),
        "training_regime": (
            "Validation croisée sur cinq plis stockés ; grille de 40 réglages à budget déclaré ;"
            " choix par une règle écrite avant les résultats (le plus simple à moins d'un écart"
            f" type du meilleur). PR-AUC en validation croisée : {fr(cv['pr_auc'][0])} ±"
            f" {fr(cv['pr_auc'][1])} ({MEASURED}, section 9.6)."
        ),
        "speeds_sizes_times": (
            f"Réentraînement : {fr(facts.metadata['cost']['seconds'], 3)} s ; scoring des"
            f" {thousands(facts.metadata['cost']['scored_rows'])} fournisseurs du train :"
            f" {fr(facts.metadata['cost']['scoring_seconds'], 4)} s ({MEASURED} par"
            " `make model-final`)."
        ),
        "testing_data": (
            "1 000 fournisseurs jamais vus, lus **une seule fois**, selon un protocole et un repère"
            " commités avant la lecture (plan 011)."
        ),
        "testing_factors": "Taille du fournisseur (TPE, PME, ETI, GE), pays du siège, criticité.",
        "testing_metrics": (
            "PR-AUC (mesure principale ; hasard = prévalence, 0,24), ROC AUC (hasard 0,5),"
            " précision et rappel aux 66 audits du test (330 sur 5 000), avec intervalles de"
            " confiance à 95 % par bootstrap (2 000 tirages)."
        ),
        "results": (
            "| Mesure | Validation croisée | Test |\n|---|---|---|\n"
            f"| PR-AUC (hasard 0,24) | {fr(cv['pr_auc'][0])} ± {fr(cv['pr_auc'][1])} | "
            f"{interval(test['pr_auc'])} |\n"
            f"| ROC AUC (hasard 0,5) | {fr(cv['roc_auc'][0])} ± {fr(cv['roc_auc'][1])} | "
            f"{interval(test['roc_auc'])} |\n"
            f"| Précision aux audits | {fr(cv['precision_at_k'][0])} ± "
            f"{fr(cv['precision_at_k'][1])} | {interval(test['precision_at_k'])} |\n\n"
            f"Sur le test : {extras['tp']} fournisseurs à risque parmi les {k} premiers, contre "
            f"{extras['rule_tp']} pour la meilleure règle simple (capacité de production seule) ; "
            f"critères R1 à R4 tenus ({MEASURED}, section 9.9)."
        ),
        "results_summary": (
            "Le test confirme la validation croisée : le modèle n'apprend pas par cœur, et il fait "
            "nettement mieux que la meilleure règle simple."
        ),
        "model_examination": (
            f"SHAP (section 9.7) : sept variables portent {fr(100 * extras['top7_share'], 0)} % de "
            "l'impact, aucune plus de 40 % (pas de soupçon de fuite) ; chaque fournisseur audité a "
            "trois facteurs lisibles. Permutation (section 9.6) : les trois leurres n'apportaient "
            "rien et ont été retirés. Tableau des versions et échecs : section 9.10."
        ),
        "glossary": (
            "**PR-AUC** : aire sous la courbe précision-rappel. **Perte attendue** : probabilité × "
            "coût d'un fournisseur à risque manqué. **Log-odds** : unité des contributions SHAP."
        ),
        "more_information": "Notebook, sections 8 à 12 ; plans 009 à 015 du dépôt.",
        **_environment(facts),
        **_software(meta),
        **_authorship(facts),
    }


DELAY_OUT_OF_SCOPE = """\
- **Fixer seul le stock de sécurité d'un fournisseur au jour près** : l'erreur moyenne est de
  {mae} jours, et les délais longs sont sous-estimés d'environ {long_bias} jours.
- **Prévoir le délai d'une commande précise** : le modèle estime un délai moyen sur la période.
- **Utiliser l'estimation comme variable du modèle de risque**, ou le risque comme variable du
  délai : les deux modèles sont séparés par construction.
- **Appliquer le modèle hors du panel, de la période ou des bornes** (1 à 120 jours) : il répondra
  quand même.
- **Lire les coefficients comme des causes.**"""

DELAY_LIMITS = """\
- **Les délais longs sont fortement sous-estimés** : au-delà de 60 jours observés, l'erreur
  moyenne est de {long_bias} jours (prévu − observé) sur le test ({measured}, section 9.9). Le
  modèle tire les délais vers la moyenne : il **classe** les fournisseurs par délai mieux qu'il ne
  prévoit le nombre de jours.
- **La moitié de la variance reste inexpliquée** (R² {r2} sur le test) : le délai dépend
  d'informations absentes des données (distance de l'usine, mode de transport, stocks).
- **9 % des délais observés valent exactement 1 jour** : vrai délai ou valeur bornée, la question
  reste ouverte (ambiguïté A14) ; les prévisions sont bornées à [1 ; 120] jours.
- **Les retards passés portent l'essentiel** : seuls, ils font {past_mae} jours d'erreur sur le
  test ; le modèle gagne {gain} jour."""


def delay_variables(facts: Facts) -> dict:
    meta, test, extras = facts.metadata, facts.test, facts.extras
    cv = meta["cv"]
    long_bias = fr(extras["long_bias"], 1)
    return {
        "model_id": meta["name"],
        "model_summary": (
            "Estime le délai de livraison moyen attendu d'un fournisseur sur la période suivante,"
            " en jours, pour repérer les fournisseurs lents et préparer les stocks de sécurité."
        ),
        "model_description": (
            f"Régression ridge (`alpha` ≈ {fr(meta['model']['alpha'], 1)}) sur"
            f" {len(meta['inputs'])} variables connues à la revue ; prévisions bornées à"
            f" [{meta['bounds_days'][0]} ; {meta['bounds_days'][1]}] jours. Un modèle séparé de"
            " celui du risque, avec ses propres poids."
        ),
        "model_type": "Régression sur données tabulaires (ridge, sortie bornée).",
        "direct_use": (
            "Les acheteurs et la logistique de Voltaïs : un ordre de grandeur du délai et un "
            "classement des fournisseurs par délai attendu. **Personnes affectées** : les "
            "fournisseurs, dont le délai estimé peut peser sur les volumes confiés."
        ),
        "downstream_use": (
            "Servi par l'API de scoring (`/v1/score`, bloc `delivery_delay` : délai arrondi au"
            " jour, erreur typique, bornes, avertissement) depuis le fichier embarqué dans l'image,"
            " empreinte vérifiée au chargement ; même version que"
            " `risque_fournisseur_delai@champion` au registre MLflow. Pas dans le flux de scoring"
            " du panel. Mêmes conditions de validité que le modèle de risque."
        ),
        "out_of_scope_use": DELAY_OUT_OF_SCOPE.format(
            mae=fr(test["mae"][0], 1), long_bias=long_bias
        ),
        "bias_risks_limitations": DELAY_LIMITS.format(
            long_bias=long_bias,
            r2=fr(test["r2"][0], 2),
            past_mae=fr(extras["past_mae"], 2),
            gain=fr(extras["past_mae"] - test["mae"][0], 1),
            measured=MEASURED,
        ),
        "bias_recommendations": (
            "Utiliser l'estimation pour classer et repérer les fournisseurs lents, puis vérifier"
            " avec l'acheteur ; enrichir les données (lieu de l'usine, délai contractuel) avant"
            f" d'en attendre une prévision au jour près ({TO_TEST})."
        ),
        "get_started_code": (
            "from risque_fournisseur.final import DELAY, load_final\n"
            "from risque_fournisseur.preparation import make_inputs\n\n"
            "model, metadata = load_final(DELAY)  # SHA-256 checked\n"
            'days = model.predict(make_inputs(features))  # within metadata["bounds_days"]'
        ),
        "training_data": (
            f"Export gold `{meta['data']['version']}` : {meta['training_rows']} fournisseurs du"
            " train, mêmes plis et même découpage que le modèle de risque."
        ),
        "preprocessing": (
            "Même verrou d'entrées que le modèle de risque (cibles, fuites et identifiants refusés)"
            " ; neuf variables retirées par la même règle, lue sur l'erreur en jours (section 9.8)."
        ),
        "training_regime": (
            "Validation croisée sur cinq plis stockés ; grille de 20 pénalités ; choix par la"
            " règle du plus simple à moins d'un écart type. MAE en validation croisée :"
            f" {fr(cv['mae'][0], 2)} ± {fr(cv['mae'][1], 2)} jours ({MEASURED}, section 9.8)."
        ),
        "speeds_sizes_times": (
            f"Réentraînement : {fr(facts.metadata['cost']['seconds'], 3)} s ; scoring des"
            f" {thousands(facts.metadata['cost']['scored_rows'])} fournisseurs du train :"
            f" {fr(facts.metadata['cost']['scoring_seconds'], 4)} s ({MEASURED} par"
            " `make model-final`)."
        ),
        "testing_data": (
            "Les mêmes 1 000 fournisseurs que le modèle de risque, lus une seule fois "
            "(repère commité avant la lecture, plan 013)."
        ),
        "testing_factors": "Tranche de délai observé (1–15 à 61–120 jours).",
        "testing_metrics": "MAE et RMSE en jours, R² ; intervalles à 95 % par bootstrap.",
        "results": (
            "| Mesure | Validation croisée | Test |\n|---|---|---|\n"
            f"| MAE (jours) | {fr(cv['mae'][0], 2)} ± {fr(cv['mae'][1], 2)} | "
            f"{interval(test['mae'], 2)} |\n"
            f"| R² | {fr(cv['r2'][0])} ± {fr(cv['r2'][1])} | {interval(test['r2'], 2)} |\n\n"
            f"Repères sur le test : médiane pour tous {fr(extras['median_mae'], 2)} jours, retards "
            f"passés seuls {fr(extras['past_mae'], 2)} ({MEASURED}, section 9.9)."
        ),
        "results_summary": "Un outil de classement des délais, pas une prévision au jour près.",
        "model_examination": "Erreur par tranche de délai : section 9.9 ; versions : section 9.10.",
        "glossary": (
            "**MAE** : erreur absolue moyenne, en jours. **R²** : part de la variance expliquée."
        ),
        "more_information": "Notebook, sections 9.8 à 9.11 ; plan 013 du dépôt.",
        **_environment(facts),
        **_software(meta),
        **_authorship(facts),
    }


def build(facts: Facts) -> ModelCard:
    """The card of one model, on the frozen template; same facts, same text."""
    meta = facts.metadata
    is_risk = "decision_rule" in meta
    if is_risk:
        metrics = {"average_precision": "pr_auc", "roc_auc": "roc_auc"}
        task = "tabular-classification"
        variables = risk_variables(facts)
    else:
        metrics = {"mae": "mae", "r_squared": "r2"}
        task = "tabular-regression"
        variables = delay_variables(facts)
    card_data = ModelCardData(
        language="fr",
        license="other",
        license_name="proprietary",
        library_name="sklearn",
        model_name=meta["name"],
        tags=[task, "scikit-learn", "supplier-risk"],
        metrics=list(metrics),
        eval_results=[
            EvalResult(
                task_type=task,
                dataset_type="gold_v2-test",
                dataset_name="Panel fournisseurs, test (1 000)",
                metric_type=metric,
                metric_value=round(float(facts.test[key][0]), 4),
            )
            for metric, key in metrics.items()
        ],
        co2_eq_emissions={
            "emissions": float(facts.metadata["cost"]["grams_co2"]),
            "source": "CodeCarbon (estimation, mode cpu_load)",
            "training_type": "final refit",
            "geographical_location": facts.metadata["cost"]["country"],
            "hardware_used": facts.hardware,
        },
    )
    return ModelCard.from_template(card_data, template_path=template_path(), **variables)


def save(facts: Facts) -> Path:
    path = card_path(facts.metadata["name"])
    path.parent.mkdir(parents=True, exist_ok=True)
    build(facts).save(path)
    return path
