# Model parameters

The [HD ring and grid attractor](simulation.py) advance together on a 1 ms clock. A conjunctive population shifts the grid input along the internal heading. The [protocol registry](sweeps.py) specifies the intervention for each run.

| Quantity | Baseline or range |
| --- | --- |
| HD ring and grid module | 100 cells and a 100 × 100 grid with hexagonal periodicity |
| Membrane and adaptation time constants | 10 ms and 100 ms in both networks |
| Theta period | 100 ms, also the analysis window when theta is off |
| Adaptation gain | HD 15, grid 10 |
| Septal modulation coefficient | HD 0.28, grid 0.5 |
| Speed gain and grid scale ratio | 0.5 and 1 |
| Conjunctive phase shift | Base shift 1/9 in grid phase coordinates, scaled by 1 + v/3 |
| Heading correction and HD threshold | Backward shift factor 1.2 and threshold at one third of the peak |
| HD and grid noise | 0.05 and 0.5 in model units |
| Adaptation scan | 7–18 at fixed spacing. Low-speed gains 35 and 45 are extrapolations. |

During coupled straight running the HD theta amplitude is 0.28 × 0.5 = 0.14. The isolated ring uses 1 + α cos(φ) directly, giving an amplitude of 0.28 at full drive. For the classic HD phenotype, (α, m̄) = (0, 15). The width control uses (0, 0).

The [HD assay](hd_cells.py) computes tuning and internal direction from incoming rates before each update. The Poisson events for Figs. 5C and 7D use the updated rate of cell 50, one step (1 ms) later. Widths are reported as 4σ in degrees. The phase plots repeat each event 360° higher for display.

[Baseline and per-protocol changes](reference/parameters.json) · [Turning-phase estimator](author_phase.py)

## Opening movie

The README animation uses [`AUTHOR_STRAIGHT`](sweeps.py) on a gently curving exploration path (seed 0). This example uses a square torus, speed gain 1, HD and grid adaptation gains of 12 and 20, and theta coefficients of 0.4 and 0.6. Video S2 repeats the same 20 cycles at relative grid spacings of 0.5, 1 and 1.5, changing only the inverse spacing (`ratio`). The middle panel uses the S1 trace. The main experiments retain the shared baseline above.
