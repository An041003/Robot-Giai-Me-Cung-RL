"""Isolated log-recorder tests; fixtures never enter live HIL experiment folders."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_pa3_phone_session.py"
SPEC = importlib.util.spec_from_file_location("pa3_recorder", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
RECORDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RECORDER)


def test_preflight_is_not_an_experiment(tmp_path):
    session = SimpleNamespace(
        status=lambda: {"frame_count": 0, "outcome": "not_started"},
        export_telemetry=lambda: {"run_id": "fixture", "started_at": None,
                                  "calibration": None, "archived_runs": []},
    )
    RECORDER.persist_session(session, tmp_path)
    assert not (tmp_path / "trials").exists()
    assert json.loads((tmp_path / "status.json").read_text())["frame_count"] == 0


def test_failed_and_archived_trials_survive_reset(tmp_path):
    # Explicit unit-test fixtures, not measurements or live camera uploads.
    old = {"run_id": "fixture-old", "started_at": "fixture-time", "outcome": "failed",
           "telemetry": [{"reason": "camera_timeout"}]}
    current = {"run_id": "fixture-new", "started_at": "fixture-time", "outcome": "running",
               "calibration": {"fixture": True}, "telemetry": []}
    session = SimpleNamespace(
        status=lambda: {"frame_count": 3, "outcome": current["outcome"]},
        export_telemetry=lambda: {**current, "archived_runs": [old]},
    )
    RECORDER.persist_session(session, tmp_path)
    current["outcome"] = "stopped"
    RECORDER.persist_session(session, tmp_path)
    current.update(started_at=None, run_id="fixture-after-reset")
    RECORDER.persist_session(session, tmp_path)
    trials = tmp_path / "trials"
    assert len(list(trials.glob("*.json"))) == 2
    assert json.loads((trials / "fixture-old.json").read_text())["outcome"] == "failed"
    assert json.loads((trials / "fixture-new.json").read_text())["outcome"] == "stopped"
    assert not list(trials.glob("*.tmp"))
