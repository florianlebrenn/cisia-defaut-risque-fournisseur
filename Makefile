# Use the delivered models (README.md). Another supplier: make predire FOURNISSEUR=mon_fournisseur.json
FOURNISSEUR ?= exemple_fournisseur.json

.PHONY: install predire risque

# Install the package and its libraries, at the exact versions of uv.lock.
install:
	uv sync --frozen

# Risk of default and delivery delay of one supplier, with both models.
predire:
	uv run --frozen python predire.py $(FOURNISSEUR)

# Risk in detail: probability, criticality of the category, expected loss, model fingerprint.
risque:
	uv run --frozen risque-fournisseur predict --json $(FOURNISSEUR)
