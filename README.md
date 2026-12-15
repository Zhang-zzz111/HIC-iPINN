# HIC-iPINN

Hard-constrained initial-condition incremental physics-informed neural networks for transient seepage in reservoir-bank slopes.

| Directory | Contents |
| --- | --- |
| [PINN](PINN/) | Steady and transient networks for rise and drawdown, spatial and temporal XPINNs, component variants, random seeds, gating functions and initial-field perturbations |
| [MLP](MLP/) | Multilayer perceptron models, fitted weights, rate and amplitude prediction, and pressure-head and phreatic-line results |
| [XGBoost](XGBoost/) | Fitted tree ensembles, training and prediction scripts, and scenario results |
| [GeoStudio](GeoStudio/) | SEEP/W projects, mesh, hydraulic inputs, numerical reference fields, and hydraulic parameter and conductivity-field experiments |
| [COMSOL](COMSOL/) | Independent steady and transient cross-checks and 80-scenario runtime benchmarks |
| [Stability](Stability/) | SLOPE/W projects, pore-pressure inputs and paired factors of safety on the prescribed slip surface |

## Run a prediction

The reference environment uses Python 3.11.14 and PyTorch 2.9.0 with CUDA 12.8. Use an NVIDIA GPU and a compatible driver for the published residuals, random-seed checks and conductivity experiments. The PDE residuals depend on how PyTorch differentiates `torch.clamp` at its bounds. Run the commands from the repository root.

~~~bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python predict.py --help
~~~

The output contains node IDs, coordinates, predicted pressure head and zero-pressure phreatic-line coordinates. Rate is the positive magnitude in m/d. The direction selects the rise or drawdown model. The default mesh uses the [6,601 prediction coordinates](GeoStudio/mesh/prediction_nodes_6601.csv).

The model choices are `HIC-iPINN`, `MLP`, `XGBoost`, `XPINN-Spatial`, `XPINN-Temporal`, `Soft-IC`, `Hard-IC-direct`, `Soft-IC-direct` and `Without-PDE`. The model folders contain the fitted weights and the corresponding training and evaluation scripts.

## Reproduce the model comparisons

~~~bash
python drawdown_physics.py
python evaluate_extrapolation.py
~~~

The physical checks recompute the pointwise pressure-head residuals and boundary fluxes from the five fitted drawdown networks. The water budget uses trapezoidal integration of the archived storage and discharge histories. The option `--recompute-budget` also evaluates the spatial quadrature from the network at every integration time. Figure 10 uses the ratio of the Without-PDE mean absolute residual to the HIC-iPINN residual for the same region, rate and time. The [per-case ratios](PINN/Components/Without-PDE/drawdown/physical_checks/pde_ratios.csv) retain full precision.

The extrapolation command compares all five models for the six supplementary cases in Table F.2. It uses the [GeoStudio reference fields and phreatic lines](GeoStudio/benchmark/extended/) and exports both MAEs and the underlying predictions. Figure 7(d) uses the [HIC-iPINN phreatic-line RMSE values for rise](PINN/HIC-iPINN/rise/results/figure7d_rmse_labels.csv).

The nodal workbooks in the model directories use `Signed_Error` for prediction minus reference and `Absolute_Error` for its magnitude. For the daily spreadsheets in the simulation release, calculate MAE as the average absolute difference between the prediction and reference columns.

## Solver setup

Run the solver scripts from the repository root. Set `GEOSTUDIO_GEOCMD` to the full path of GeoCmd.exe and `COMSOL_BATCH` to the full path of comsolbatch.exe. Extract the two SEEP/W native solution archives into `GeoStudio/native/` for the COMSOL cross-check. The [GeoStudio data index](GeoStudio/DATA.md) lists both archives.

## Numerical models and data

[Infiltration and mesh refinement](GeoStudio/verification/) · [Inference and training costs](PINN/Benchmark/)

The [evaluation data release](https://github.com/Zhang-zzz111/HIC-iPINN/releases/tag/data-v2) contains the drawdown diagnostics, component fields and the six extended test cases. Daily nodal predictions, training inputs and native solver solutions are available in the [simulation and daily-output release](https://github.com/Zhang-zzz111/HIC-iPINN/releases/tag/data-v1). Download indexes are available for [PINN](PINN/DATA.md), [MLP](MLP/DATA.md), [XGBoost](XGBoost/DATA.md), [GeoStudio](GeoStudio/DATA.md), [COMSOL](COMSOL/DATA.md) and [SLOPE/W](Stability/DATA.md).
