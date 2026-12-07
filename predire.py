"""Score one supplier with the two delivered models: risk of default, then delivery delay.

uv run --frozen python predire.py exemple_fournisseur.json      # make predire
"""

import json
import sys
from pathlib import Path

import pandas as pd

from risque_fournisseur.final import load_final

MODELS = (
    ("risk_logistic_v1", "probabilité de défaillance"),
    ("delay_ridge_v1", "délai de livraison prévu (jours)"),
)


def main(path: str) -> None:
    supplier = json.loads(Path(path).read_text(encoding="utf-8"))
    for name, label in MODELS:
        pipeline, metadata = load_final(name)  # checks the model's SHA-256 before loading it
        inputs = pd.DataFrame([supplier])[metadata["inputs"]]
        if name.startswith("risk"):
            shown = f"{pipeline.predict_proba(inputs)[0, 1]:.3f}"
        else:
            shown = f"{pipeline.predict(inputs)[0]:.1f}"
        print(f"{label:34s} {shown:>6s}   ({name}, sha256 {metadata['sha256'][:12]})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "exemple_fournisseur.json")
