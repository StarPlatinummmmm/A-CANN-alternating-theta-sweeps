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

To analyze saved trajectories, run `python reproduce.py events` for per-cycle measurements or `python reproduce.py readouts` for paired sweep and phase statistics. The latter uses the full model output. Run `python reproduce.py validation` for additional trajectories with independent seeds and a model autocorrelation control.

## Recordings and movies

```sh
python reproduce.py experiment
python reproduce.py figures
```

The experiment stage downloads the public [AVN recordings](https://doi.org/10.6084/m9.figshare.22802861) and [grid-cell recordings](https://doi.org/10.1038/s41586-021-04268-7). File sizes, sources and checksums are listed in [data-sources.json](data-sources.json). Use `--data PATH` to select a download directory. Network access is required for the first download.

The figure stage reads both model and experimental results and writes PDFs and GIFs to `results/figures/`. For the opening movie alone, run `python movies.py S1`. For the population plates alone, run `python plates.py` after the model stage.

## Tests

```sh
python -m pytest -q
python -m analysis.cb_parameters --check reference/parameters.json
```

The parameter check reads the live protocol definitions and compares them with the [parameter table](reference/parameters.json).
