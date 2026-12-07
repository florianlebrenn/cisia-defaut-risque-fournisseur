"""Why the final model scores one supplier where it does: its factors, served with it (plan 031).

The model is linear: the weight of a prepared column is its coefficient times its gap to the
training mean, ``beta * (x - mean)``, in log-odds; the base (log-odds of the training mean) plus all
the weights gives the log-odds of the score, exactly. This is the SHAP value of a linear model with
the whole training set as background (checked against ``shap`` in the tests), computed here without
the library, which the API image does not hold.

The training means are not all in the model: numeric columns are centred by the scaler, one-hot
columns and the ISO flag are not. They are written once, next to the model, in ``reference.json``,
with the hash of the model they belong to.

Weights are summed back to the variables of the gold (a modality, a missing flag, the variable
itself), as in section 9.7. A supplier gets all its non-zero factors, strongest first, each with its
direction and its share of the explanation (absolute weights, rounded to 5 points); the main ones
are the first up to 80 % of the explanation, never fewer than 3 (R6). Weights themselves are never
served: a buyer cannot read log-odds, and exact weights would ease the extraction of the model.
A variable that weighs only by its missing flag (the annual volume) is served as "filled in: yes or
no", never with its amount, which the model does not read.

The global explanation (plan 033) is what the model leans on in general: the mean absolute weight of
each variable over its training suppliers, as a share. It belongs to the model, not to the panel of
the day: it is computed once with the reference (the API image holds no training data) and served
the same on every call. Shares are rounded to 5 points and come with a direction, never a weight.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from risque_fournisseur.preparation import BOOLEAN, NOMINAL, NUMERIC, ORDINAL

REFERENCE = "reference.json"
MAIN_COVER = 0.80  # the main factors explain at least this share (plan 031)
MIN_MAIN = 3  # R6: three readable factors at least
SHARE_STEP = 5  # shares are served in steps of 5 points
UP, DOWN = "augmente le risque", "baisse le risque"
BY_MODALITY, FILLED_IN = "selon la modalité", "renseigné ou non"

LEARNED = ("sante_x_dependance", "ecart_defaut_qualite_categorie")
MISSING_PREFIX = "missingindicator_"
LABELS = {
    "sante_financiere_note": "santé financière",
    "dependance_ca_pct": "dépendance à notre CA",
    "retards_livraison_passes_pct": "retards de livraison passés",
    "taux_defaut_qualite_pct": "défauts qualité",
    "note_audit_fournisseur": "note du dernier audit",
    "capacite_production": "capacité de production",
    "chiffre_affaires_keur": "chiffre d'affaires",
    "volume_annuel_keur": "volume d'achat annuel",
    "nb_litiges_12m": "litiges sur 12 mois",
    "nb_commandes_12m": "commandes sur 12 mois",
    "delai_paiement_convenu_jours": "délai de paiement",
    "anciennete_calculee_ans": "ancienneté",
    "ratio_volume_ca": "volume ÷ CA",
    "panier_moyen_keur": "panier moyen",
    "taille_fournisseur": "taille",
    "criticite": "criticité de la catégorie",
    "categorie_achat": "catégorie d'achat",
    "pays_siege": "pays du siège",
    "commentaire_theme": "thème du commentaire",
    "couleur_logo": "couleur du logo",
    "region_siege": "région du siège",
    "jour_referencement": "jour de référencement",
    "certifie_iso": "certification ISO",
    "certif_exigee_absente": "certification exigée absente",
    "sante_x_dependance": "santé × dépendance",
    "ecart_defaut_qualite_categorie": "défauts − moyenne de la catégorie",
}


def source_variable(column: str) -> str:
    """The variable of the gold a prepared column comes from (modality, missing flag, itself)."""
    if column.startswith(MISSING_PREFIX):
        column = column.removeprefix(MISSING_PREFIX)
    for variable, values in NOMINAL.items():
        if column in {f"{variable}_{value}" for value in values}:
            return variable
    if column in (*NUMERIC, *ORDINAL, *BOOLEAN, *LEARNED):
        return column
    raise KeyError(f"prepared column with no known source variable: {column}")


def build_reference(pipeline: Pipeline, X_train: pd.DataFrame, model_sha256: str) -> dict:
    """The zero of the balance: training means, prepared (for the weights) and shown (for a buyer).

    Shown means are those the model sees: a numeric input is imputed with its training median
    before it is averaged; the ISO flag is a share of certified suppliers.
    """
    prepared = pipeline[:-1].transform(X_train)
    coefficients = pd.Series(pipeline[-1].coef_[0], index=prepared.columns)
    active = coefficients[coefficients != 0].index
    by_variable = pd.Series(active, index=active).groupby(source_variable)
    # a variable whose only weight is its missing flag: what counts is whether it is filled in
    missing_only = sorted(v for v, cols in by_variable if cols.str.startswith(MISSING_PREFIX).all())
    shown = {}
    for variable in X_train.columns:
        if variable in NUMERIC:
            values = X_train[variable].astype(float)
            shown[variable] = float(values.fillna(values.median()).mean())
        elif variable in BOOLEAN:
            shown[variable] = float(X_train[variable].astype(float).mean())
    reference = {
        "model_sha256": model_sha256,
        "training_rows": len(X_train),
        "prepared_means": {c: float(v) for c, v in prepared.mean().items()},
        "shown_means": shown,
        "missing_only": missing_only,
    }
    reference["global"] = global_summary(pipeline, reference, X_train)
    return reference


def _global_direction(variable: str, coefficients: pd.Series, missing_only: list[str]) -> str:
    """How a variable moves the risk in general: read on its own column, when it has one."""
    if variable in missing_only:
        return FILLED_IN
    coefficient = coefficients.get(variable, 0.0)
    if coefficient == 0:  # a category: one column per modality, each with its own sign
        return BY_MODALITY
    effect = UP if coefficient > 0 else DOWN
    return f"oui : {effect}" if variable in BOOLEAN else f"plus élevé : {effect}"


def global_summary(pipeline: Pipeline, reference: dict, X_train: pd.DataFrame) -> dict:
    """Share of each used variable in the mean absolute weight over the training set (plan 033)."""
    grouped, _ = weights(pipeline, reference, X_train)
    strength = grouped.abs().mean()
    prepared = pipeline[:-1].transform(X_train.head(1))
    coefficients = pd.Series(pipeline[-1].coef_[0], index=prepared.columns)
    return {
        "rows": len(grouped),
        "shares": {v: float(s) for v, s in (strength / strength.sum()).items()},
        "directions": {
            v: _global_direction(v, coefficients, reference["missing_only"]) for v in strength.index
        },
    }


def write_reference(directory: Path, reference: dict) -> Path:
    path = directory / REFERENCE
    path.write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")
    return path


def read_reference(directory: Path, model_sha256: str) -> dict:
    """The reference saved with a model; refused if it was computed for another model."""
    reference = json.loads((directory / REFERENCE).read_text(encoding="utf-8"))
    if reference["model_sha256"] != model_sha256:
        raise ValueError(f"{REFERENCE} was computed for another model")
    return reference


def weights(pipeline: Pipeline, reference: dict, frame: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """(weights by variable of the gold, one row per supplier; base), in log-odds.

    Only the variables the model uses (a non-zero coefficient) are kept: the others weigh nothing.
    """
    prepared = pipeline[:-1].transform(frame)
    means = pd.Series(reference["prepared_means"])[prepared.columns]
    coefficients = pd.Series(pipeline[-1].coef_[0], index=prepared.columns)
    by_column = (prepared - means) * coefficients
    grouped = by_column.T.groupby(source_variable, sort=False).sum().T
    used = (coefficients != 0).groupby(source_variable, sort=False).any()
    base = float(pipeline[-1].intercept_[0] + (coefficients * means).sum())
    return grouped.loc[:, used[used].index], base


def _shown(value, digits: int = 1):
    if value is None or isinstance(value, (bool, str, int)):
        return value
    return round(float(value), digits)


def _main_count(share: pd.Series) -> tuple[int, float]:
    """(number of main factors, share they cover): up to 80 % of the explanation, at least 3."""
    cumulative = share.cumsum()
    main = max(MIN_MAIN, int((cumulative < MAIN_COVER - 1e-12).sum()) + 1)
    main = min(main, len(share))
    return main, (float(cumulative.iloc[main - 1]) if main else 0.0)


def _step(share: float) -> int:
    return int(SHARE_STEP * round(100 * share / SHARE_STEP))


def describe_global(reference: dict) -> dict:
    """What the model leans on in general, as served: shares in steps of 5 points, no weight."""
    share = pd.Series(reference["global"]["shares"]).sort_values(ascending=False, kind="stable")
    main, covered = _main_count(share)
    factors = []
    for position, (variable, value) in enumerate(share.items()):
        label = LABELS[variable]
        if variable in reference["missing_only"]:
            label = f"{label} renseigné"
        factors.append(
            {
                "variable": variable,
                "label": label,
                "share_pct": _step(value),
                "direction": reference["global"]["directions"][variable],
                "main": position < main,
            }
        )
    return {
        "n_main_factors": main,
        "share_explained_by_main_factors_pct": _step(covered),
        "factors": factors,
    }


def describe(row: pd.Series, supplier: dict, reference: dict) -> dict:
    """The factors of one supplier, as served: main ones first, shares in steps of 5 points."""
    strength = row.abs()
    row = row[strength > 0]
    strength = strength[row.index].sort_values(ascending=False, kind="stable")
    total = strength.sum()
    share = strength / total if total else strength
    main, covered = _main_count(share)
    factors = []
    for position, variable in enumerate(strength.index):
        mean = reference["shown_means"].get(variable)
        value, label = _shown(supplier.get(variable)), LABELS[variable]
        if variable in reference["missing_only"]:
            value, label, mean = value is not None, f"{label} renseigné", None
        factors.append(
            {
                "variable": variable,
                "label": label,
                "value": value,
                "reference": (
                    None if mean is None else _shown(mean, 2 if variable in BOOLEAN else 1)
                ),
                "direction": UP if row[variable] > 0 else DOWN,
                "share_pct": _step(share[variable]),
                "main": position < main,
            }
        )
    return {
        "n_main_factors": main,
        "share_explained_by_main_factors_pct": _step(covered),
        "factors": factors,
    }
