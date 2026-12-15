# SEEP/W verification

[Table D.2](Table_D.2.csv) reports pressure head differences between GeoStudio and the openRE reference for the one-dimensional infiltration benchmark of Celia et al. (1990). The openRE grid spacing was 0.0003125 m. The three GeoStudio runs halved the mesh spacing and time step together.

[Table D.4](Table_D.4.csv) reports six reservoir rise and drawdown cases. Mesh comparisons use a fixed time step of 0.25 d. Time step comparisons use a 1.25 m mesh. Each pair compares two GeoStudio solutions.

Run `python GeoStudio/verification/compare.py` to summarize the reported differences. The CSV files contain aggregate errors. The original solver projects and pointwise fields for these two tables are not included.

To calculate errors from paired pressure heads, run `python GeoStudio/verification/compare.py --pairs heads.csv`. Supply columns `head_a_m` and `head_b_m` in metres, with one pair per matching spatial location. For the column benchmark, pair the GeoStudio and openRE profiles. For refinement, pair the coarse and fine solutions.
