"""Command-line entry point for the complete Current Biology reproduction."""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", choices=["model", "experiment", "figures", "all"])
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--data", type=Path, default=Path("data"))
    a = p.parse_args()
    r = a.results
    if a.target in ("all", "model"):
        from sweeps import protocols, reproduce

        for name, condition in protocols():
            for seed in range(
                10 if name.startswith(("speed-", "spacing-", "table-speed-")) else 1
            ):
                reproduce(name, condition, seed, r / f"{name}_seed{seed}")
        run("hd_cells.py", "--out", r / "hd")
        run("audit.py", "--results", r, "--out", r / "audit")
    if a.target in ("all", "experiment"):
        run("fetch_data.py", "all", "--out", a.data)
        run("avn.py", a.data / "avn", r / "avn")
        run(
            "gardner.py",
            a.data / "gardner/Toroidal_topology_grid_cell_data.zip",
            r / "gardner",
        )
    if a.target in ("all", "figures"):
        run("plates.py", "--results", r, "--out", r / "figures")
        run("circuit.py", "--hd", r / "hd", "--out", r / "figures")
        run("movies.py", "all", "--results", r, "--out", r / "figures")


if __name__ == "__main__":
    main()
