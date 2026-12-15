# MLP

The rise and drawdown folders contain separate 66,817-parameter networks. Each folder includes the model and training code, best checkpoint, training log and predictions. The selected epochs were 4,200 for rise and 6,000 for drawdown.

Run amplitude extrapolation with `amplitude.py`. Use `--extended` for the supplementary tests.

[Daily prediction downloads](DATA.md) · [Prediction entry point](../predict.py)

The [extended test fields](https://github.com/Zhang-zzz111/HIC-iPINN/releases/download/data-v2/extended-predictions.zip) include the predictions used for Table F.2. The `rate/` folders in the daily downloads contain the predictions for the baseline rates.
