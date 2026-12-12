"""Check the saved registry, reconstruction of full conditions and drift diagnostics."""

import json
from dataclasses import asdict

from analysis import cb_parameters as audit


def test_every_saved_protocol_reconstructs_its_condition():
    saved = json.loads(audit.TABLE.read_text())
    assert not list(audit.differences(audit.parameters(), saved))
    for name, condition in audit.sweeps.protocols():
        assert saved["baseline"] | saved["changes"][name] == asdict(condition)


def test_reports_protocol_removal_and_boolean_type(tmp_path, monkeypatch, capsys):
    saved = audit.parameters()
    del saved["changes"]["straight"]
    saved["input_law"]["normalize"] = int(saved["input_law"]["normalize"])
    path = tmp_path / "altered.json"
    path.write_text(json.dumps(saved))
    monkeypatch.setattr(audit.sys, "argv", ["cb_parameters.py", "--check", str(path)])
    assert audit.main() == 1
    errors = capsys.readouterr().err
    assert "changes.straight: missing" in errors
    assert "input_law.normalize:" in errors


def test_author_straight_runtime_from_table():
    saved = json.loads(audit.TABLE.read_text())
    condition = audit.simulation.Condition(
        **(saved["baseline"] | saved["changes"]["author-straight"])
    )
    law = audit.simulation.InputLaw(**saved["input_law"])
    trace = audit.simulation.run(condition, steps=8, seed=0, law=law)
    assert trace["xy"].shape == (8, 2)
    assert trace["hd_rates"].shape == (8, 100)
    assert trace["gc_peak"].shape == (8,)
