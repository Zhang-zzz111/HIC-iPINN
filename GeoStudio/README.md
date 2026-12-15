# GeoStudio / SEEP/W

| Folder | Contents |
| --- | --- |
| [projects](projects/) | Rise and drawdown projects for the 80-scenario comparison, in GeoStudio XML format |
| [mesh](mesh/) | 6,601-node mesh, connectivity and scenario specifications shared with the COMSOL comparisons |
| [hydraulic_sensitivity](hydraulic_sensitivity/) | SEEP/W inputs and results for one-at-a-time ±20% variations of saturated conductivity, matric suction scale and retention-curve shape at 2.7 m/d (Table 6A) |
| [conductivity_fields](conductivity_fields/) | SEEP/W material fields and projects for homogeneous and spatially variable conductivities (Table 6B) |
| [Ks_0.696](Ks_0.696/) | Forty rise and forty drawdown scenarios and extended reference projects at 0.696 m/d (Table F.3) |
| [benchmark](benchmark/) | Batch solver and timing scripts and measured SEEP/W run times |

[Native solver output and reference fields](DATA.md) include 40 rise and 40 drawdown baseline solutions, hydraulic sensitivity and heterogeneity studies, and the supplementary extrapolation cases. Open the XML projects using GeoStudio/SEEP/W. The benchmark used GeoStudio 2012 and the parallel direct solver.

The [SEEP/W–COMSOL comparisons](../COMSOL/independent_validation/results/) include pressure heads and phreatic-line elevations for the two initial equilibria and six transient scenarios.

[Infiltration benchmark and refinement results](verification/)
