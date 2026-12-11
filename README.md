# Alternating theta sweeps in head-direction and grid cells

Reproduction code for *A systems model of alternating theta sweeps via firing rate adaptation*, by Zilong Ji, Tianhao Chu, Si Wu and Neil Burgess, *Current Biology* 35 (2025), 709–722. The model follows a head-direction ring and a grid-cell attractor on the same 1 ms clock. Conjunctive cells shift grid input in the direction represented by the ring. Each output trace includes both decoded estimates and the animal’s position and heading. [Paper](https://doi.org/10.1016/j.cub.2024.08.059) · [Authors’ original code](https://github.com/ZilongJi/GridCellThetaSweeps)

![Head-direction activity and decoded grid-cell position during exploration](examples/video-S1.gif)

[Recomputed figures](examples/figures) · [Grid module movie](examples/video-S2.gif) · [Experimental decoding movie](examples/video-S3.gif) · [Numerical checks against the paper and author code](validation/README.md)

The opening movie follows a seeded canns-lib agent through 20 consecutive theta cycles after a 2 s warm-up. The dark blue trace follows the current decoded sweep and the pale traces retain earlier cycles in the same spatial frame. For this demonstration the agent changes speed slowly (60 s coherence time) and turns gently (angular velocity SD 28°/s, coherence time 0.4 s). The ring and grid use the released straight-run neural parameters. Regenerate it with `python movies.py S1 --out examples`. The paper’s random exploration protocol is available separately as `python sweeps.py random`.

## Run the straight-track comparison

Python 3.12 or 3.13 with CPU JAX is sufficient. Each coupled run contains 100 HD units and 10,000 grid units. Allow several GB of memory per concurrent simulation, especially for noisy recurrent matrices.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python sweeps.py straight
python validate.py results/straight_seed0/traces.npz
```

The regression compares the decoded HD angle and both toroidal phase coordinates with an archived run of the authors’ straight-track script. It also evaluates sweep angles with the authors’ peak-selection method. The numerical agreement with the released implementation and the comparison with the published values are documented separately. [Validation results](validation/straight.json)

## Reproduce the figures and movies

```sh
python reproduce.py model
python reproduce.py experiment
python reproduce.py figures
```

Run all three stages with `python reproduce.py all`. Population scans are grouped by protocol and seed, including ten seeds per speed and grid spacing. A separate five-speed scan uses the parameters printed in Tables S1–S2, also with ten seeds per speed. Completed population runs are reused. The experiment stage downloads about 1.7 GB of public recordings, verifies file sizes and MD5 checksums, and fits the AVN and grid-cell data. Give a fresh output directory for an independent experimental reanalysis. The figure stage writes vector PDFs and three GIFs. Each stage accepts `--results PATH`, and the experimental stage also accepts `--data PATH`.

| Paper result | Command or input |
| --- | --- |
| Fig. 1, S1. Circuit, HD tuning, two periodic grid fields, model current step | `python hd_cells.py`, then `python circuit.py` |
| Fig. 2, S2–S4. Direction and location sweeps, turns, grid spacing, outward and inward firing | `python sweeps.py list` lists protocols. `python plates.py` renders the decoded trajectories and population summaries. |
| Fig. 3. Alternation, angle dispersion and physical reach versus speed | Ten speed gains × ten seeds |
| Fig. 4, S5. HD and GC adaptation gradients, sampled area, loss of adaptation | Thirteen gains in each attractor and the adaptation-off control |
| Fig. 5. Three HD cell classes, tuning width, offset-dependent skipping and turning-angle phase | `python hd_cells.py`. The offset scan includes twenty independent noise seeds per rhythmic cell class. |
| Fig. 6. AVN cell classifications, tuning width, spike autocorrelation and skipping | `python avn.py data/avn results/avn` after `python fetch_data.py avn` |
| Fig. 7. HD and GC septal attenuation | Eight septal gains in the HD ring, with smooth and orbiting GC controls |
| Fig. S6. Held-out position decoding | `python gardner.py data/gardner/Toroidal_topology_grid_cell_data.zip results/gardner` after `python fetch_data.py gardner` |
| Fig. S7. Eight one-at-a-time sensitivity scans | Eleven parameter values per scan. Score range summarizes sensitivity. |
| Videos S1–S3 | `python movies.py all` animates simulated HD/GC sweeps, three grid modules and held-out experimental decoding. |

The Yoshida patch-clamp recording in Fig. 1E and the 35-cell dorsoventral regression in Fig. 4C are attributed to the source study and excluded from recomputation. All other experimental fits in this repository start from the public archives. The schematic and example panels are newly rendered. [Yoshida et al.](https://doi.org/10.1371/journal.pone.0073904) · [AVN data](https://doi.org/10.6084/m9.figshare.22802861) · [Grid-cell data](https://doi.org/10.1038/s41586-021-04268-7)

## Implementation and interpretation

- **Dynamics.** `PaperHD` and `PaperGrid` specialize the official CANNs `DirectionCellNetwork` and `GridCellNetwork`. Both use the CANNs differential equations, integrator and population decoder. The adapters implement the released input kernel, heading offset and coordinate conventions. The square noiseless recurrent sum uses circular convolution. Noisy recurrent connectivity and the hexagonal lattice use the library’s dense update. [CANNs](https://pypi.org/project/canns/)
- **Motion.** The Rust-backed `canns_lib.spatial.Environment` and `Agent` generate free exploration and replay prescribed spatial tasks. An imposed heading time series drives the separate fixed-head and rotating-head experiments. Fitting, decoding of experimental spikes, and plotting use NumPy, SciPy and Matplotlib. [canns-lib](https://pypi.org/project/canns-lib/)
- **Coordinate conventions.** Population protocols use radians on the neural sheet and model units in physical space. In the default straight run the animal moves at 45°. The square model reproduces the authors’ baseline implementation. The hexagonal model uses the triangular-lattice transform for the module-spacing experiment. The experiment decoder reports centimeters.
- **Estimators.** `cycles.csv` uses one row per complete 100 ms cycle after warm-up. `measurements.py` additionally computes features using smoothed extrema and phase/physical excursions relative to the animal. The regression test evaluates the original straight-run angle estimator on the exact common window.
- **Readouts.** The figure-specific parameters in the authors’ scripts differ in places from the printed tables. The straight-run test follows the released script. The 1% reference recurrent-noise amplitude for S7 is an explicit reconstruction choice. The three single-cell exemplars use the authors’ adaptation settings. Their separate width comparison uses a zero-adaptation classic control. The model offset scan exploits rotational symmetry to record five preferred directions on a common clock.
- **Experimental comparison.** The AVN reanalysis fits 106 theta-modulated cells and recovers a positive width–skipping correlation, *r* = 0.403 (*p* = 1.85 × 10⁻⁵). The published values are 0.41 and 1.53 × 10⁻⁵. The S6 analysis uses a continuous-position Gaussian KDE on 4 cm output bins and a random-walk Poisson smoother, with separate training and test folds. The downloadable module arrays contain 163 and 544 cells for the two rats. The main Methods give the same counts. The supplement caption gives 164 and 544. The five fast bouts per rat are seeded selections. [AVN statistics](validation/statistics.json) · [Gardner sessions](validation/gardner.json)
