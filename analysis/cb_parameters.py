"""Compare the CB parameter table with the live protocol registry; export on request."""

import argparse
import json
import sys
from dataclasses import asdict
from inspect import signature
from pathlib import Path

TABLE = Path(__file__).resolve().parents[1] / "reference/parameters.json"
import simulation
import sweeps


def parameters():
    base = asdict(sweeps.BASE)
    changes = {}
    for name, condition in sweeps.protocols():
        if name in changes:
            raise ValueError(f"Duplicate protocol name: {name}")
        changes[name] = {
            key: value
            for key, value in asdict(condition).items()
            if value != base[key]
            or isinstance(value, bool) != isinstance(base[key], bool)
        }
    law = asdict(simulation.InputLaw())
    for entry in (simulation.run, simulation.PaperGrid.__init__):
        if list(differences(law, asdict(signature(entry).parameters["law"].default))):
            raise ValueError(
                f"{entry.__qualname__} law default differs from InputLaw()"
            )
    return {"baseline": base, "changes": changes, "input_law": law}


def differences(live, saved, path=""):
    if isinstance(live, dict) and isinstance(saved, dict):
        for key in sorted(live.keys() | saved.keys()):
            field = f"{path}.{key}" if path else key
            if key not in saved:
                yield f"{field}: missing from table"
            elif key not in live:
                yield f"{field}: unexpected in table"
            else:
                yield from differences(live[key], saved[key], field)
    elif isinstance(live, list) and isinstance(saved, list) and len(live) == len(saved):
        for index, (left, right) in enumerate(zip(live, saved, strict=True)):
            yield from differences(left, right, f"{path}[{index}]")
    elif live != saved or isinstance(live, bool) != isinstance(saved, bool):
        yield f"{path}: source={live!r}, table={saved!r}"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument(
        "--check",
        type=Path,
        default=TABLE,
        metavar="TABLE",
        help="Table to verify (default: reference/parameters.json)",
    )
    modes.add_argument(
        "--export",
        type=Path,
        metavar="NEW_FILE",
        help="Create a new JSON snapshot at this path",
    )
    args = cli.parse_args()
    live = parameters()
    if args.export is not None:
        payload = json.dumps(live, indent=2, allow_nan=False) + "\n"
        with args.export.open("x", encoding="utf-8") as stream:
            stream.write(payload)
        return 0
    saved = json.loads(args.check.read_text(encoding="utf-8"))
    errors = list(differences(live, saved))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(
        f"Verified {len(live['baseline'])} baseline fields, {len(live['changes'])} protocols and {len(live['input_law'])} input-law defaults."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
