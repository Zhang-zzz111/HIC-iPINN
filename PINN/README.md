# Physics-informed models

| Folder | Experiments and files |
| --- | --- |
| [Steady](Steady/) | Direction-specific equilibrium networks and frozen weights |
| [HIC-iPINN](HIC-iPINN/) | Rise and drawdown training and prediction scripts, selected checkpoints, daily errors and physical-consistency diagnostics. Drawdown uses the exposed-bank complementarity condition. |
| [Components](Components/) | Soft initial condition, hard initial condition with direct prediction, soft initial condition with direct prediction, and model without the PDE residual. Each has its own weights for rise and drawdown. |
| [XPINN](XPINN/) | Spatially and temporally decomposed comparison models, by direction |
| [Random_seeds](Random_seeds/) | Runs for seeds 2025, 2026 and 2027, with [endpoint errors by seed](Random_seeds/endpoint_errors_per_seed.csv) and time-aggregated errors in period_results. |
| [Gating](Gating/) | Exponential, hyperbolic-tangent and rational gates, training configurations, fitted weights and seed statistics. The run summaries give cumulative mass-balance errors as percentages. |
| [Initial_field_perturbations](Initial_field_perturbations/) | Imposed steady-field perturbations and changes in transient pressure-head and phreatic-line predictions (Section 6.3) |
| [Conductivity_fields](Conductivity_fields/) | Separate rise and drawdown fits for the homogeneous field H0 and variable fields H1 and H2 with conductivity coefficients of variation of 0.3 and 0.6 (Table 6B) |
| [Uniform_Ks_0.696](Uniform_Ks_0.696/) | Reconstructed steady fields, retrained transient networks and outputs at a uniform saturated conductivity of 0.696 m/d. [Endpoint metrics](Uniform_Ks_0.696/snapshots/Ks0696_retrained_snapshot_metrics.csv) correspond to Table F.3. |

The [prediction entry point](../predict.py) uses the steady and transient weights in this directory. The complete 40-rate drawdown output is in [HIC-iPINN/drawdown/results/daily](HIC-iPINN/drawdown/results/daily/). Rise fields, XPINN predictions and training tensors are grouped in the [PINN data downloads](DATA.md). For the random-seed and initial-field-perturbation experiments extract the respective inputs ZIP into its experiment folder. Extract the conductivity-field training packages into the corresponding rise or drawdown folder.

For the baseline training scripts, extract the two [GeoStudio reference-field packages](../GeoStudio/DATA.md) into `GeoStudio/fields/`, preserving their `rise/` and `drawdown/` folders. The original experiment drivers also identify the GeoStudio or COMSOL installation and working directories used for numerical solution and data export.
