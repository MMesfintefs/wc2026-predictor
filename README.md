# 2026 World Cup predictor • completed tournament archive

The original prediction model remains in this repository, including its commit history. The tournament finished on July 19, 2026 (Spain 1–0 Argentina after extra time). The archive in `data/predictions.json` separates completed results and standings from historically recorded forecast snapshots. Results are sourced from the official FIFA schedule and the group-stage result dataset cited in the JSON.

The July 3 and July 19 forecast values are preserved as originally recorded; the July 19 snapshot precedes the final kickoff. The old model's state included incomplete knockout results and questionable group-stage row counts, so these forecasts and model-selection metrics are not represented as a clean prospective backtest.

Scheduled regeneration is disabled. The manual workflow validates the archive. Run `python scripts/validate_archive.py` locally for the same structural checks.
