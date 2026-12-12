# Population cycle readouts

[The event estimator](analysis/events.py) measures location and heading in the same theta windows. Each simulation writes `common-events.csv` and records counts under `common_readout` in `summary.json`.

```sh
python -m analysis.measurements results/straight_seed0 --events-out results/straight-events.csv
python reproduce.py events
```

## Window and denominator

The trace clock is 1 ms. Analyze complete absolute 100-ms windows in the second half. Select the strongest positive forward-projection peak in each window. A valid GC sweep needs a preceding and following trough inside the analysis interval and positive GC activity at its tip. For HD, use the heading offset at the strongest smoothed population-rate peak in the same window. GC angles are signed relative to the movement axis. The primary GC vector runs from the animal to the decoded tip. The world-coordinate trough-to-tip chord and animal-relative chord have separate columns.

| Quantity | Numerator and denominator |
|---|---|
| Coverage | Finite GC tip angles / all complete windows. The per-row bracket flag and a finite directional estimate can differ for a zero-length vector. |
| Same side | Same-sign angles / windows with finite, nonzero HD and GC angles. |
| Switch fraction | Opposite GC signs / adjacent complete windows with finite, nonzero GC angles in both. An invalid middle window breaks adjacency. |

Zero eligible pairs yield a null fraction. Missing peaks, edge troughs, peak multiplicity, peak rates, projection rise, chord length and animal displacement remain inspectable. The 10% and 50% rate-floor counts quantify amplitude sensitivity. Small movement can make direction poorly resolved; no extra speed threshold is imposed here.

For straight seed 0, 19 of 20 windows yield a direction. All 19 paired estimates agree on side, and all 18 adjacent pairs switch side. The mean absolute animal-to-tip angle is 40.03° and the mean world-coordinate chord angle is 25.22°.
