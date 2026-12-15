# A systems model of alternating theta sweeps via firing rate adaptation

[![Current Biology 2025](https://img.shields.io/badge/Current%20Biology-2025-blue)](https://doi.org/10.1016/j.cub.2024.08.059)
[![Code license MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](#license)
[![Original code on GitHub](https://img.shields.io/badge/Original%20Code-GridCellThetaSweeps-lightgrey)](https://github.com/ZilongJi/GridCellThetaSweeps)

**Zilong Ji<sup>1,2,3†</sup>, Tianhao Chu<sup>3†</sup>, Si Wu<sup>3&#42;</sup>, and Neil Burgess<sup>1,2&#42;</sup>**

<sup>1</sup> UCL Institute of Cognitive Neuroscience, University College London<br>
<sup>2</sup> UCL Queen Square Institute of Neurology, University College London<br>
<sup>3</sup> School of Psychological and Cognitive Sciences, Peking University<br>
<sub>† Equal contribution · &#42; Corresponding authors (<a href="mailto:siwu@pku.edu.cn">siwu@pku.edu.cn</a>, <a href="mailto:n.burgess@ucl.ac.uk">n.burgess@ucl.ac.uk</a>)</sub>

---

<p align="center">
  <img src="examples/video-S1.gif" alt="Head-direction activity and decoded grid-cell position during exploration" width="88%" />
  <br />
  <sub><b>Open-field exploration (Video S1)</b> · Internal heading and decoded position alternate together over 20 theta cycles. <a href="PARAMETERS.md#opening-movie">Authors’ example settings</a></sub>
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="examples/video-S2.gif" alt="Simultaneous left–right sweeps at three grid spacings on the S1 path" width="100%" />
      <br />
      <sub><b>Grid modules (Video S2)</b> · The same run as S1 at three grid spacings. All panels share one spatial scale.</sub>
    </td>
    <td align="center" width="50%">
      <img src="examples/video-S3.gif" alt="Eleven successive left–right offsets decoded from a selected run by rat Q" width="100%" />
      <br />
      <sub><b>Experimental decoding (Video S3)</b> · A <a href="REPRODUCIBILITY.md#experimental-movie">selected run</a> from Gardner et al. shows 11 alternating offsets relative to the rat’s path.</sub>
    </td>
  </tr>
</table>

## Overview

During open-field exploration, the brain’s internal estimate of heading sweeps to either side of the animal’s actual heading on successive theta cycles. In our [*Current Biology* study](https://doi.org/10.1016/j.cub.2024.08.059), we asked how these directional sweeps guide the locations represented by grid cells.

In the baseline model, a 100-cell head-direction (HD) ring and a 10,000-cell grid-cell (GC) network on a hexagonal torus evolve together in 1 ms steps. Firing rate adaptation and medial septal theta input drive the alternating sweeps of internal heading. Conjunctive grid × direction cells shift the input to the grid network along that heading, so the decoded position sweeps to the same side as the directional signal. Running speed modulates the strength of this input.

The simulations use [CANNs](https://pypi.org/project/canns/1.5.0/) for navigation tasks, network dynamics and population decoding, and [canns.analyzer.visualization](https://pypi.org/project/canns/1.5.0/) for the animal-path and decoded-position panels. The spatial environment and the agent come from the CANNs navigation task itself; [canns-lib](https://pypi.org/project/canns-lib/0.12.0/) reaches this repository only as the spatial backend underneath CANNs.

[Recomputed figures](examples/figures/) · [Results by figure](COVERAGE.md) · [Model parameters](PARAMETERS.md) · [Cycle readouts](CYCLE_READOUTS.md) · [Reproduction guide](REPRODUCIBILITY.md)

## Quick start

Use Python 3.12 or 3.13 with CPU JAX. Run the following commands from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py straight
```

In `results/straight_seed0/summary.json`, the `common_readout` field reports how often heading and position sweep to the same side. In the seed-0 run, they agree in all 19 paired theta cycles, and the sweep switches sides in all 18 adjacent pairs.

## Reproduce the study

The main simulations share a [baseline circuit](PARAMETERS.md). Run `model` and `experiment` before `figures`, or use `all` to run all three stages in sequence. The opening movie runs independently.

| Command | Output |
| --- | --- |
| `python reproduce.py straight` | Single seeded straight-run trajectory and readout summary |
| `python reproduce.py model` | Full population sweeps, single-cell HD phenotypes, and phase fits |
| `python reproduce.py experiment` | Automated download and analysis of public AVN and grid-cell datasets |
| `python reproduce.py figures` | Vector PDF figures and Videos S1–S3 in `results/figures/` |
| `python movies.py S1` | Opening movie only, saved to `results/figures/video-S1.gif` |
| `python reproduce.py all` | Run `model`, `experiment`, and `figures` in sequence |
| `python -m pytest -q` | Regression tests for protocols, decoders, and readouts |

For the tested runtime versions, install from [requirements-lock.txt](requirements-lock.txt) and install `pytest` separately for the tests. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for custom output paths, individual plate rendering, and parameter checks.

## Paper figures and movies

| Paper item | Scope | Primary script / output |
| --- | --- | --- |
| Figs. 1, S1 | Circuit schematic, HD tuning, periodic grid fields, current-step adaptation | [`circuit.py`](circuit.py) · [Fig. 1](examples/figures/figure1.pdf) · [S1](examples/figures/S1-circuit.pdf) |
| Figs. 2, S2–S4 | Alternating direction and location sweeps, turns, grid spacing, outward/inward firing | [`sweeps.py`](sweeps.py), [`plates.py`](plates.py) · [Fig. 2](examples/figures/figure2.pdf) · [S2](examples/figures/S2.pdf) · [S3](examples/figures/S3.pdf) · [S4](examples/figures/S4.pdf) |
| Fig. 3 | Speed modulation of alternation score, angular dispersion, and sweep length | [`sweeps.py`](sweeps.py), [`plates.py`](plates.py) · [Fig. 3](examples/figures/figure3.pdf) |
| Figs. 4, S5 | HD/GC adaptation gradients, dorsoventral multi-module sampling, adaptation-off control | [`sweeps.py`](sweeps.py), [`plates.py`](plates.py) · [Fig. 4](examples/figures/figure4.pdf) · [S5](examples/figures/S5.pdf) |
| Fig. 5 | Three HD cell phenotypes, tuning widths, offset-dependent skipping, turning phase precession | [`hd_cells.py`](hd_cells.py), [`author_phase.py`](author_phase.py) · [Fig. 5](examples/figures/figure5.pdf) · [Widths and skipping](examples/figures/figure5-width-and-skipping.pdf) |
| Fig. 6 | Experimental AVN HD cell classification, tuning width, autocorrelation, and skipping | [`avn.py`](avn.py) · [Fig. 6](examples/figures/figure6.pdf) |
| Fig. 7 | Medial-septal theta attenuation in HD skipping/precession and GC sweep dynamics | [`hd_cells.py`](hd_cells.py), [`author_phase.py`](author_phase.py), [`sweeps.py`](sweeps.py) · [Fig. 7](examples/figures/figure7.pdf) · [HD attenuation](examples/figures/figure7-HD-attenuation.pdf) |
| Fig. S6 | Held-out state-space position decoding of experimental grid-cell recordings | [`gardner.py`](gardner.py) · [Fig. S6](examples/figures/S6.pdf) |
| Fig. S7 | One-at-a-time sensitivity analysis across eight model parameters | [`sweeps.py`](sweeps.py), [`analysis/measurements.py`](analysis/measurements.py) · [Fig. S7](examples/figures/S7.pdf) |
| Videos S1–S3 | Open-field exploration, three grid modules, and experimental decoding animations | [`movies.py`](movies.py) · [S1](examples/video-S1.gif) · [S2](examples/video-S2.gif) · [S3](examples/video-S3.gif) |

## Experimental datasets

The command `python reproduce.py experiment` downloads the public recordings listed in [data-sources.json](data-sources.json) and verifies each file’s size and MD5 checksum.

- **Anteroventral thalamic nucleus (AVN) HD cells (Fig. 6)** · Lomi, E., Jeffery, K. J., & Mitchell, A. S. (2023). Convergence of location, direction, and theta in the rat anteroventral thalamic nucleus. *iScience*, 26, 106993. [Dataset](https://doi.org/10.6084/m9.figshare.22802861)
- **Medial entorhinal cortex (MEC) grid cells (Fig. S6, Video S3)** · Gardner, R. J., et al. (2022). Toroidal topology of population activity in grid cells. *Nature*, 602, 123–128. [Article](https://doi.org/10.1038/s41586-021-04268-7)

The *in vitro* patch-clamp trace in Fig. 1E and the 35-cell dorsoventral adaptation regression in Fig. 4C originate from Yoshida, M., Jochems, A., & Hasselmo, M. E. (2013), *PLoS One*, 8, e73904 ([Article](https://doi.org/10.1371/journal.pone.0073904)), and are excluded from recomputation.

## Citation

Please cite the paper if you use the model or code in your research.

```bibtex
@article{ji2025systems,
  title={A systems model of alternating theta sweeps via firing rate adaptation},
  author={Ji, Zilong and Chu, Tianhao and Wu, Si and Burgess, Neil},
  journal={Current Biology},
  volume={35},
  number={4},
  pages={709--722.e5},
  year={2025},
  doi={10.1016/j.cub.2024.08.059}
}
```

## License

The code in this repository is released under the [MIT License](https://opensource.org/license/mit). The [published article](https://doi.org/10.1016/j.cub.2024.08.059) is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Public experimental datasets retain their original licenses.
