"""Command-line entry point for the complete Current Biology reproduction."""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True)


def analyze(module, *args):
    subprocess.run([sys.executable, "-m", f"analysis.{module}", *map(str, args)],
                   cwd=HERE, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "target",
        choices=[
            "straight",
            "model",
            "experiment",
            "figures",
            "readouts",
            "events",
            "validation",
            "all",
        ],
    )
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--events-out", type=Path, help="Common event CSV destination for events or readouts.")
    a = p.parse_args()
    if a.events_out and a.target not in ("events", "readouts"):
        p.error("--events-out applies to events or readouts")
    r = a.results.resolve()
    a.data = a.data.resolve()
    if a.target == "straight":
        run("sweeps.py", "straight", "--out", r)
        return
    if a.target == "validation":
        analyze("holdout", r / "holdout")
        analyze("avn_model_control", r / "avn-audit/model-acg.csv")
        return
    if a.target in ("all", "model"):
        from sweeps import protocols, reproduce

        for name, condition in protocols():
            for seed in range(
                10 if name.startswith(("speed-", "spacing-", "table-speed-")) else 1
            ):
                reproduce(name, condition, seed, r / f"{name}_seed{seed}")
        run("hd_cells.py", "--out", r / "hd")
        run("author_phase.py", "--out", r / "hd/author-phase")
        analyze("audit", "--results", r, "--out", r / "audit")
    if a.target in ("events", "readouts", "all", "model"):
        from analysis.cycle_readouts import export_root

        export_root(r, a.events_out or r / "audit/common-events.csv")
    if a.target in ("readouts", "all", "model"):
        analyze("paired_readouts", r, "--out", r / "audit/paired.csv")
        if a.target == "readouts":
            phase_dir = r / "hd/author-phase"
            events = phase_dir / "events.csv.gz"
            if events.exists():
                run("author_phase.py", "--events", events, "--out", phase_dir)
            else:
                print(f"Legacy HD archive: full-ring phase events unavailable. "
                      f"Generate new Fig. 5/7 data with python author_phase.py --out {phase_dir}.")
        analyze("phase_checks", r / "hd", "--out", r / "audit/phase.csv")
    if a.target in ("all", "experiment"):
        run("fetch_data.py", "all", "--out", a.data)
        run("avn.py", a.data / "avn", r / "avn")
        run(
            "gardner.py",
            a.data / "gardner/Toroidal_topology_grid_cell_data.zip",
            r / "gardner",
        )
        analyze("avn_audit", a.data / "avn", r / "avn-audit")
        analyze(
            "gardner_audit",
            a.data / "gardner/Toroidal_topology_grid_cell_data.zip",
            r / "gardner-audit",
        )
    if a.target in ("all", "figures"):
        run("plates.py", "--results", r, "--out", r / "figures")
        run("circuit.py", "--hd", r / "hd", "--out", r / "figures")
        run("movies.py", "all", "--results", r, "--out", r / "figures")


if __name__ == "__main__":
    main()
