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
