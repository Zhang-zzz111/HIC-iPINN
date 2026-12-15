# SEEP/W verification

| Table | Projects and data | Comparison |
| --- | --- | --- |
| [D.2](Table_D.2.csv) | [SEEP/W column models and nodal output](celia/seepw.zip) · [openRE profiles](celia/openre_dz0.0003125m.csv) | Pressure head at 360 s in the Celia infiltration benchmark |
| [D.4](Table_D.4.csv) | [SEEP/W slope models](refinement/projects.zip) · [Nodal fields and time histories](refinement/fields.zip) · [Run matrix](refinement/run_matrix.csv) | Successive mesh and time step refinements for six rise and drawdown cases |

## Reproduce the tables

Run the following commands from the repository root. The first reads the XML projects and node tables directly from the ZIP files and checks every row at the precision shown in the tables. The second summarizes the published errors.

~~~bash
python GeoStudio/verification/reproduce.py
python GeoStudio/verification/compare.py
~~~

To compare a separate set of paired pressure heads, run `python GeoStudio/verification/compare.py --pairs heads.csv`. Supply columns `head_a_m` and `head_b_m` in metres, with one pair per matching spatial location.

## Infiltration

The three SEEP/W runs use a 0.4 m column with an initial pressure head of −0.615 m. The top and bottom pressure heads are −0.207 and −0.615 m. Mesh spacing and time step decrease together from 0.01 m and 1 s to 0.0025 m and 0.25 s. The [paired profiles](celia/comparison_profiles.csv) use 161 depths at 60 s intervals. The [error series](celia/independent_comparison.csv) also compares the two finest openRE grids.

~~~bash
python GeoStudio/verification/celia/run_openre.py
~~~

This command solves the column problem at spacings of [0.000625 m](celia/openre_dz0.000625m.csv) and [0.0003125 m](celia/openre_dz0.0003125m.csv). It writes `recomputed_openre_*.csv` in the working directory and checks both profiles against the archived values. Table D.2 uses the finer grid.

[Richards.py](celia/Richards.py) adapts the [openRE Celia solver](https://github.com/amireson/openRE/blob/34f7feed0894f3ca2138b4c8826b820b62135f5e/celiaproblem/iresonsolution/Richards.py) to run without Numba. The VODE solver uses the BDF method with relative and absolute tolerances of 1e-9. See [Celia et al. (1990)](https://doi.org/10.1029/WR026i007p01483), [Ireson et al. (2023)](https://doi.org/10.5194/gmd-16-659-2023) and the [openRE license](celia/LICENSE_openRE).

## Mesh and time step refinement

The [run matrix](refinement/run_matrix.csv) links each analysis to its `model.xml` in the project archive and its final `node.csv` in the field archive. Extract both archives into the same directory to inspect the files in GeoStudio 2012 (SEEP/W 8.15.1.11236). Some projects contain multiple analyses. Eight cases use separate runs under `verified_runs`.

The 1.0, 2.5 and 4.5 m/d cases end on days 30, 12 and 7, respectively. For each direction and rate, the mesh comparisons hold the time step at 0.25 d and the time step comparisons hold the mesh spacing at 1.25 m. The two series share the finest solution. The archive also includes the original 2.5 m, 1 d solution for each case.

The comparison interpolates nodal total heads onto the same 161 × 41 grid. At matching elevations, total head differences equal pressure head differences. Each error measures the difference between two SEEP/W solutions.
