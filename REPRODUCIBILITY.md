# Reproducing the simulations and recordings

Install the [runtime requirements](requirements.txt) as described in the [quick start](README.md). For the tested package versions use `python -m pip install -r requirements-lock.txt` and install `pytest` for the tests. CPU JAX supports the simulations. Allow several GB of RAM per concurrent run.

## Simulations

```sh
python reproduce.py straight
python sweeps.py list
python reproduce.py model
python plates.py
```

The first command writes one seeded trajectory. The full model stage runs 428 population trials, then computes the HD cell responses and turning-phase fits. Each trial stores its parameters, seed and measurements in `summary.json`, arrays in `traces.npz` and cycle summaries in CSV. Use `--results PATH` to start a separate run. [Simulation protocols](sweeps.py) · [HD recordings](hd_cells.py) · [Phase fits](author_phase.py)

The [navigation task](simulation.py) replays prescribed paths through a CANNs action policy and lets the same CANNs task own the seeded agent for free exploration, starting at the arena centre along the initial heading. Heading follows the displacement over each 1 ms interval. Trials with fixed connectivity reuse a compiled BrainPy scan, resetting activity, adaptation and the noise seed before each run. Trials with random connection weights rebuild the network for each seed.

The animal-path and decoded-position panels are drawn by `canns.analyzer.visualization.plot_internal_position_trajectory`; the remaining paper plates stay in matplotlib because the CANNs helpers for tuning curves, raster plots and polar direction plots build their own figures and cannot be composed into the multi-panel layouts.

Free exploration (`random`, `steady-exploration`) hands the whole walk to the CANNs agent, so the realized speed gain is a property of that agent's noise: over seeds 0–7 it spans about 0.52–0.76 around the nominal 0.5, and the seed-0 walk is one draw from that spread. The free-run panels are therefore illustrations of a walk, not controlled speed measurements; every prescribed protocol replays an exact path and is unaffected.

To analyze saved trajectories, run `python reproduce.py events` for per-cycle measurements or `python reproduce.py readouts` for paired sweep and phase statistics. The latter uses the full model output. Run `python reproduce.py validation` for additional trajectories with independent seeds and a model autocorrelation control.

## Recordings and movies

```sh
python reproduce.py experiment
python reproduce.py figures
```

The experiment stage downloads the public [AVN recordings](https://doi.org/10.6084/m9.figshare.22802861) and [grid-cell recordings](https://doi.org/10.1038/s41586-021-04268-7). File sizes, sources and checksums are listed in [data-sources.json](data-sources.json). Use `--data PATH` to select a download directory. Network access is required for the first download.

The figure stage reads both model and experimental results and writes PDFs and GIFs to `results/figures/`. For the population plates alone, run `python plates.py` after the model stage.

### Model movies

Run `python movies.py S1` or `python movies.py S2` independently. Both use the [authors’ example settings](PARAMETERS.md#opening-movie) with seed 0. Video S2 rotates the path to point upward and shows all three modules at the same spatial scale. Each frame advances the model by 5 ms.

### Experimental movie

Run `python movies.py S3` after the experiment stage. To generate only the grid-cell decoding and its movie in a fresh results directory, run

```sh
python fetch_data.py gardner
python gardner.py data/gardner/Toroidal_topology_grid_cell_data.zip results/gardner
python movies.py S3
```

Video S3 illustrates a selected sequence of alternating excursions in a held-out recording from [Gardner et al. (2022)](https://doi.org/10.1038/s41586-021-04268-7). It uses one continuous interval from rat Q (fold 5, `rat_q-run4.npz`, 31,199.070–31,200.310 s). The eleven offsets describe this example only. Events are defined by decoded distance, without an independent theta phase measurement.

The dashed line traces the rat’s path, rotated with the decoded positions so that travel runs from left to right. Each square shows the most probable 4 cm bin at a 5 ms sample. Following the visual convention of [Vollan et al. (2025), Fig. 1a](https://doi.org/10.1038/s41586-024-08527-1), colour encodes elapsed time within an excursion. The preceding excursion fades for comparison.

For event timing, we smooth the distance between the rat and the decoded position with a Gaussian (σ = 10 ms) and detect peaks with at least 6 cm prominence and 80 ms separation. Successive minima delimit each excursion. The plot uses the original decoded bins and reports the signed lateral offset at every peak relative to the rat’s displacement over the surrounding 100 ms.

## Tests

```sh
python -m pytest -q
python -m analysis.cb_parameters --check reference/parameters.json
```

The parameter check reads the live protocol definitions and compares them with the [parameter table](reference/parameters.json).
