# Templates figés

## `modelcard_template.md`

Copie **verbatim** du template officiel Hugging Face des model cards, prise le **2026-10-30** dans
`huggingface_hub` 2.4.0 (`huggingface_hub/templates/modelcard_template.md`, 200 lignes, SHA-256
commençant par `e00a80ad2ddca9db`).

Pourquoi une copie plutôt que le template livré avec la bibliothèque : ses sections suivent les
versions de `huggingface_hub` ; une card régénérée plus tard n'aurait plus la structure de celle que le
jury a lue. La copie rend aussi la génération hors ligne (ni réseau, ni jeton).

Ne pas modifier ce fichier : la prose propre au cas vit dans `risque_fournisseur/model_card.py`.
