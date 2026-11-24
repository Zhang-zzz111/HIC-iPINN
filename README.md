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

The four main test rates are 0.8, 2.7, 4.5 and 4.7 m/d, evaluated on Days 37, 11, 7 and 6, respectively. Additional cases cover rate and amplitude extrapolation and retraining at a uniform saturated hydraulic conductivity of 0.696 m/d. Lengths are in metres and time is in days unless stated otherwise.

## Run a prediction

Install the packages in [requirements.txt](requirements.txt) in a Python 3.11 environment. The archived networks use PyTorch 2.9 and the tree models use XGBoost 3.2.

~~~bash
python -m pip install -r requirements.txt
python predict.py --model HIC-iPINN --direction drawdown --rate 4.5 --day 8 --extended --output outputs/drawdown_day8.npz
~~~

The output contains node IDs, coordinates, predicted pressure head and zero-pressure phreatic-line coordinates. Rate is the positive magnitude in m/d. The direction selects the rise or drawdown model. The example uses the [6,601-node mesh](GeoStudio/mesh/mesh_nodes_6601.csv) and the extended prediction at Day 8.

The model choices are `HIC-iPINN`, `MLP`, `XGBoost`, `XPINN-Spatial`, `XPINN-Temporal`, `Soft-IC`, `Hard-IC-direct`, `Soft-IC-direct` and `Without-PDE`. The model folders contain the fitted weights and the corresponding training and evaluation scripts.

## Numerical models and data

Daily nodal predictions, reference fields and native solver solutions are available in the [numerical data release](https://github.com/Zhang-zzz111/HIC-iPINN/releases/tag/data-v1). Download indexes are available for [PINN](PINN/DATA.md), [MLP](MLP/DATA.md), [XGBoost](XGBoost/DATA.md), [GeoStudio](GeoStudio/DATA.md), [COMSOL](COMSOL/DATA.md) and [SLOPE/W](Stability/DATA.md).
