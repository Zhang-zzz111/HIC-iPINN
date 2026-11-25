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

The four main pressure-head and phreatic-line snapshots use Days 37, 11, 7 and 6 for rates of 0.8, 2.7, 4.5 and 4.7 m/d, respectively. The drawdown physical diagnostics use the following evaluation times.

| Rate (m/d) | Table 2 and Figure 10 time (d) |
| ---: | ---: |
| 0.8 | 37.5 |
| 2.7 | 30 / 2.7 |
| 4.5 | 7 |
| 4.7 | 30 / 4.7 |

The prediction and physical-diagnostic programs read the full-precision times and GeoStudio boundary discharges from the [drawdown case file](PINN/HIC-iPINN/drawdown/results/table2_physics/cases.csv).

## Run a prediction

Install the packages in [requirements.txt](requirements.txt) in a Python 3.11 environment. The archived networks use PyTorch 2.9 and the tree models use XGBoost 3.2.

~~~bash
python -m pip install -r requirements.txt
python predict.py --model HIC-iPINN --direction drawdown --rate 4.5 --day 8 --extended --output outputs/drawdown_day8.npz
~~~

The output contains node IDs, coordinates, predicted pressure head and zero-pressure phreatic-line coordinates. Rate is the positive magnitude in m/d. The direction selects the rise or drawdown model. The example uses the [6,601 prediction coordinates](GeoStudio/mesh/prediction_nodes_6601.csv) and the extended prediction at Day 8.

The model choices are `HIC-iPINN`, `MLP`, `XGBoost`, `XPINN-Spatial`, `XPINN-Temporal`, `Soft-IC`, `Hard-IC-direct`, `Soft-IC-direct` and `Without-PDE`. The model folders contain the fitted weights and the corresponding training and evaluation scripts.

## Reproduce the model comparisons

~~~bash
python predict.py --model Without-PDE --direction drawdown --rate 4.5 --physical-endpoint --output outputs/component_day7.npz
python drawdown_physics.py
python evaluate_extrapolation.py
~~~

The physical checks recompute the pointwise pressure-head residuals and boundary fluxes from the five fitted drawdown networks. The water budget uses trapezoidal integration of the archived storage and discharge histories. The option `--recompute-budget` also evaluates the spatial quadrature from the network at every integration time. Figure 10 uses the ratio of the Without-PDE mean absolute residual to the HIC-iPINN residual for the same region, rate and time. The [per-case ratios](PINN/Components/Without-PDE/drawdown/physical_checks/pde_ratios.csv) retain full precision.

The extrapolation command evaluates all five comparison models at 0.5 m/d on Day 60, 5.5 m/d on Day 5 and 4.5 m/d on Day 8 in each direction. It uses the [GeoStudio reference fields and phreatic lines](GeoStudio/benchmark/extended/) and exports both MAEs and the underlying predictions. Figure 7(d) uses the [original HIC-iPINN rise chart labels](PINN/HIC-iPINN/rise/results/figure7d_rmse_labels.csv).

The nodal workbooks in the model directories use `Signed_Error` for prediction minus reference and `Absolute_Error` for its magnitude. For the original daily spreadsheets in the simulation release, calculate MAE as the average absolute difference between the prediction and reference columns.

## Numerical models and data

The [evaluation data release](https://github.com/Zhang-zzz111/HIC-iPINN/releases/tag/data-v2) contains the drawdown diagnostics, Day 7 component fields and the six extended test cases. Daily nodal predictions, training inputs and native solver solutions are available in the [simulation and daily-output release](https://github.com/Zhang-zzz111/HIC-iPINN/releases/tag/data-v1). Download indexes are available for [PINN](PINN/DATA.md), [MLP](MLP/DATA.md), [XGBoost](XGBoost/DATA.md), [GeoStudio](GeoStudio/DATA.md), [COMSOL](COMSOL/DATA.md) and [SLOPE/W](Stability/DATA.md).
