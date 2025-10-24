# AI Instit Bot — V2

**Nouveautés vs V1.1 :**
- **Ensemble** LightGBM + Transformer (fallback auto si dépendances absentes).
- **Régimes de marché** (k-means si dispo, sinon heuristique vol).
- **CV temporelle interne** (rolling K-fold) dans chaque fenêtre d'entraînement.
- **Stress tests** (coûts/slippage/latence) intégrés au backtest.
- **Anti-fuite**: normalisations locales + embargo.

## Commandes
```bash
pip install pyyaml
# (Optionnel) données réelles :
pip install ccxt
# (Optionnel) modèles :
pip install lightgbm torch --extra-index-url https://download.pytorch.org/whl/cpu
# Lancer tout
python run_pipeline.py --config configs/pipeline.yaml --mode all
# Sans rapports internes
python run_pipeline.py --config configs/pipeline.yaml --mode all --no-reports
```


## v2.3 (instit upgrades)
- Fix: `simple_summary_console` ajouté (plus d'ImportError).
- Data: cache de téléchargement (skip si CSV existant et suffisant) + `force_download` flag.
- Config: `training.seed`, `training.device` (`auto`/`cpu`/`cuda`), `mixed_precision` (Torch AMP), `training.hpo.lgbm` (Optuna).
- Pipeline: seeds & device appliqués globalement; downloader lit les nouveaux flags.
- Models: Torch stub avec AMP si `cuda`; LGBM prêt pour HPO (si `optuna` dispo).
