# Computational costs

Run `python PINN/Benchmark/summarize.py` to calculate the inference estimate in Table 3 and total costs in Table D.5.

## Online inference

`inference_runs.csv` contains 20 repetitions per rate for 40 rates. The three columns are the July reference rise run and the paired November rise and drawdown runs. Each run includes input transfer, network prediction and retrieval of pressure heads at 6,601 nodes.

For each of the first five repetition indices, sum the durations across rates. Scale the November drawdown total by the ratio of the mean July and November rise totals (3.74323853). Add the July rise total for the same repetition. The five calibrated estimates give 5.259 ± 0.059 s (mean ± sample standard deviation). The paired November measurements average 1.405 s before calibration.

Run `python PINN/Benchmark/measure.py` to benchmark the included networks on the current device. It performs three warm-ups and 20 timed repetitions per rate and writes measurements to `outputs/measured_inference.csv`.

## Offline costs

`offline_runs.csv` reports seconds by direction. The shared steady solve, label generation and raw input preparation together took 110.56 s. Steady and transient training took 643.95 s and 4,883.07 s. The total includes the shared solve once. `cost_inputs.csv` gives the solver setup and online times for 80 scenarios. Break-even counts use the difference in setup costs divided by the online time saved per scenario, rounded up.
