# Alternating theta sweeps in head-direction and grid cells

Reproduction code for *A systems model of alternating theta sweeps via firing rate adaptation*, by Zilong Ji, Tianhao Chu, Si Wu and Neil Burgess, *Current Biology* 35 (2025), 709–722. The model follows a head-direction ring and a grid-cell attractor on the same 1 ms clock. Conjunctive cells shift grid input in the direction represented by the ring. Each output trace includes both decoded estimates and the animal’s position and heading. [Paper](https://doi.org/10.1016/j.cub.2024.08.059) · [Authors’ original code](https://github.com/ZilongJi/GridCellThetaSweeps)

![Head-direction activity and decoded grid-cell position during exploration](examples/video-S1.gif)

[Figures](examples/figures/) · [Grid modules](examples/video-S2.gif) · [Experimental decoding](examples/video-S3.gif)

As the simulated animal follows a gently curving path, the internal heading swings from side to side and the decoded grid position sweeps out on alternate sides of the path. The opening movie shows 20 theta cycles using the [authors’ example settings](PARAMETERS.md#opening-movie).

## Run a straight trajectory

Use Python 3.12 or 3.13. From the repository root, run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py straight
```

Open `results/straight_seed0/summary.json` and look under `common_readout`. In the example run, heading and position agree on the side of the sweep in 19 of 19 paired cycles, and the side switches in all 18 adjacent pairs. The [cycle definitions](CYCLE_READOUTS.md) explain which cycles enter each count.

## Reproduce the study

The simulations use [CANNs](https://pypi.org/project/canns/1.5.0/) for the two attractors and [canns-lib](https://pypi.org/project/canns-lib/0.12.0/) for the environment and agent. The shared baseline links a 100-cell head-direction ring to a 10,000-cell grid module. Each intervention varies the parameter or behavior under study.

| Command | Output |
| --- | --- |
| `python reproduce.py model` | Population sweeps, single-cell responses and summary tables |
| `python reproduce.py experiment` | AVN recordings and grid-cell decoding from public datasets |
| `python reproduce.py figures` | Figures and three movies from the two stages above |
| `python reproduce.py all` | All three stages in sequence |
| `python -m pytest -q` | Tests of the protocols, decoders and readouts |

[Reproduction guide](REPRODUCIBILITY.md) · [Parameters](PARAMETERS.md) · [Results by figure](COVERAGE.md)
