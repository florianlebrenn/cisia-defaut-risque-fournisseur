"""Command line: score one supplier or a whole panel with the final risk model (P5.01, P5.02).

    risque-fournisseur predict --supplier FOU-000813      # looked up in the gold export
    risque-fournisseur predict --json supplier.json       # the 17 inputs, cleaned
    risque-fournisseur score-panel                        # every supplier of the gold export

``--supplier`` needs ``RF_PSEUDONYMISATION_KEY``: the gold export only holds pseudonyms.
``score-panel`` writes the panel summary read by the API (cut-offs, counts, no identifier); the
per-supplier table, which holds pseudonyms, is written only on request (``--out``).
"""

import json
from pathlib import Path
from typing import Annotated

import typer

from risque_fournisseur.config import find_project_root, get_settings
from risque_fournisseur.gold.export import load_gold
from risque_fournisseur.predict import (
    INPUTS,
    Scorer,
    Supplier,
    panel_summary,
    suppliers_from_features,
)
from risque_fournisseur.silver.pseudonymise import supplier_key

app = typer.Typer(help="Score suppliers with the final risk model.", no_args_is_help=True)

Gold = Annotated[str, typer.Option(help="Version of the gold export to read.")]


@app.command()
def predict(
    supplier: Annotated[
        str | None, typer.Option(help="Supplier id (FOU-...), looked up in the gold export.")
    ] = None,
    json_file: Annotated[
        Path | None, typer.Option("--json", help="JSON file holding the 17 cleaned inputs.")
    ] = None,
    gold: Gold = "gold_v2",
) -> None:
    """Probability of risk and expected loss of one supplier."""
    if (supplier is None) == (json_file is None):
        raise typer.BadParameter("give exactly one of --supplier or --json")
    if json_file is not None:
        record = Supplier.model_validate(json.loads(json_file.read_text(encoding="utf-8")))
    else:
        features, _ = load_gold(gold)
        key = supplier_key(supplier, get_settings().pseudonymisation_key)
        if key not in features.index:
            raise typer.BadParameter(f"{supplier} is not in {gold}")
        record = suppliers_from_features(features.loc[[key]])[0]
    result = Scorer.load().score(record)
    typer.echo(json.dumps({"inputs": record.model_dump(), **result}, indent=2, ensure_ascii=False))


@app.command("score-panel")
def score_panel(
    gold: Gold = "gold_v2",
    regime: Annotated[str, typer.Option(help="Monitoring regime: manual or automated.")] = "manual",
    summary: Annotated[
        Path | None, typer.Option(help="Summary file for the API (default: from the settings).")
    ] = None,
    out: Annotated[
        Path | None, typer.Option(help="Optional CSV, one row per supplier (holds pseudonyms).")
    ] = None,
) -> None:
    """Rank a whole panel by expected loss; propose audits, then monitoring, within capacity."""
    features, _ = load_gold(gold)
    scorer = Scorer.load()
    panel = scorer.score_panel(features[list(INPUTS)], regime=regime)
    facts = panel_summary(panel, scorer.model, gold, regime)
    path = summary or find_project_root() / get_settings().panel_summary_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    if out is not None:  # the review list carries the main factors of each supplier (plan 031)
        panel = panel.join(scorer.explain_panel(features[list(INPUTS)]))
        panel.to_csv(out, index_label="fournisseur_key")
    monitoring = facts["monitoring_cutoff_eur"]
    typer.echo(
        f"{facts['suppliers']} suppliers scored -> {path}\n"
        + "".join(f"  {measure}: {count}\n" for measure, count in facts["counts"].items())
        + f"  audit cut-off (expected loss): {facts['audit_cutoff_eur']:,.0f} EUR\n"
        + "  monitoring cut-off (expected loss): "
        + (f"{monitoring:,.0f} EUR" if monitoring is not None else "none")
    )


@app.command()
def drift(
    window: Annotated[
        str, typer.Option(help="normal: the test panel; crisis: the same panel in a downturn.")
    ] = "normal",
    gold: Gold = "gold_v2",
    out_dir: Annotated[Path | None, typer.Option(help="Where the report is written.")] = None,
) -> None:
    """Drift of a panel against the training reference (docs/monitoring/drift_spec.md)."""
    from risque_fournisseur import drift as d

    if window not in ("normal", "crisis"):
        raise typer.BadParameter("window: normal or crisis")
    features, outcomes = load_gold(gold)
    scorer = Scorer.load()
    reference = features[outcomes["split"] == "train"].copy()
    current = features[outcomes["split"] == "test"].copy()
    if window == "crisis":
        current = d.crisis(current)
    for frame in (reference, current):
        frame[d.SCORE] = scorer.probability(suppliers_from_features(frame[list(INPUTS)]))
    table = d.drift_table(reference, current)
    facts = d.summary(table, window, len(reference), len(current))
    folder = out_dir or find_project_root() / "reports/drift"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / f"drift_{window}.csv", index_label="variable")
    (folder / "drift_latest.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    typer.echo(table[["kind", "psi", "status"]].round(3).to_string())
    typer.echo(f"alert: {facts['alert']}  ->  {folder / 'drift_latest.json'}")
