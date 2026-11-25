# Limit-equilibrium stability calculations

The [rise](rise/) and [drawdown](drawdown/) directories contain pressure-head inputs converted to pore-water pressure, boundary load settings, the analysis scripts and the factor-of-safety time series at 0.8, 2.7 and 4.7 m/d. The two calculations for each scenario use the same prescribed soil–bedrock slip surface and mechanical parameters. They differ in the pressure heads supplied by GeoStudio or HIC-iPINN.

The [rise](rise/factor_of_safety_timeseries.csv) and [drawdown](drawdown/factor_of_safety_timeseries.csv) time series contain the paired factors of safety computed with the simplified Janbu method. Both solved SLOPE/W projects are available in the [native project download](DATA.md).

The rise SLOPE/W calculation can use the paired pressure-head records in `rise/pore_pressure_inputs/`. Set `GEOSTUDIO_GEOCMD` to the local GeoCmd executable and run `python Stability/rise/scripts/run_rise_stability.py --stage solve` from the repository root. To rebuild the hydraulic inputs from daily SEEP/W output, extract `seepw-rise-40-solutions.zip`, set `SEEPW_RISE_FIELDS` to its `rise` directory, and use `--stage all`.
