# MLP

The rise and drawdown folders contain separate 66,817-parameter networks. Each folder includes the model and training code, best checkpoint, training log and predictions. The selected epochs were 4,200 for rise and 6,000 for drawdown.

The time-extrapolation entry is `amplitude.py`. Use `--extended` with the prediction script for the 0.5 m/d, Day 60 cases.

[Daily prediction downloads](DATA.md) · [Prediction entry point](../predict.py)

The [extended test fields](https://github.com/Zhang-zzz111/HIC-iPINN/releases/download/data-v2/extended-predictions.zip) use the evaluation times and GeoStudio phreatic lines specified in Table F.2. The `rate/` folders in the daily downloads contain the ordinary rate-prediction runs.
