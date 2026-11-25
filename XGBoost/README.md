# XGBoost

The rise and drawdown folders contain fitted XGBoost models in JSON, feature definitions, training summaries, feature-importance tables and results. The selected boosting rounds were 2,592 for rise and 4,178 for drawdown.

The prediction script loads the saved ensemble for the requested water-level direction. Extended evaluation uses CPU tree prediction.

[Daily prediction downloads](DATA.md) · [Prediction entry point](../predict.py)

The [extended test fields](https://github.com/Zhang-zzz111/HIC-iPINN/releases/download/data-v2/extended-predictions.zip) use the evaluation times and GeoStudio phreatic lines specified in Table F.2. The `rate/` folders in the daily downloads contain the ordinary rate-prediction runs.
