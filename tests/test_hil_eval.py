"""Scientific and schema checks for actual rendered/kinematic experiments."""
import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from maze_robot.app.hil_eval import (
    FIGURES,
    _scientific_digest,
    aggregate_rows,
    read_eval_config,
    run_control_trial,
    run_eval_suite,
    summarize_hil_or_real_logs,
    verify_reproduction,
)
from maze_robot.rl.qlearning import train_q_learning
from maze_robot.sim.generation import generate_maze


@pytest.fixture(scope="module")
def small_config():
    cfg = read_eval_config()
    cfg.update(sizes=[5], maze_seeds=[11,22], training_seeds=[7], noise_seeds=[7],
               vision_headings_deg=[0,42,-90], vision_positions=2)
    cfg["training"]["episodes"] = 400
    return cfg


@pytest.fixture(scope="module")
def suite(tmp_path_factory, small_config):
    return run_eval_suite(tmp_path_factory.mktemp("suite") / "run", small_config)


def test_real_exports_and_figures_have_expected_schema(suite):
    manifest = json.loads((suite / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"] == {"algorithm_evaluations":6,"training_runs":2,
                                  "control_trials":8,"vision_samples":12}
    assert manifest["physical_validation"] == "PENDING_DEVICE_EXPERIMENT"
    with (suite / "multi_size_summary.csv").open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert {r["algorithm"] for r in rows} == {"BFS","A*","Q-Learning"}
    assert {r["max_steps"] for r in rows} == {"300"}
    for name in FIGURES:
        with Image.open(suite/name) as img:
            assert img.width >= 2900
            assert img.info["dpi"][0] == pytest.approx(300,abs=.1)
    control = json.loads((suite/"open_vs_closed_summary.json").read_text(encoding="utf-8"))
    assert len(control["rows"]) == 8
    assert all(0 < row["path_efficiency"] <= 1 for row in control["rows"] if row["success"])
    assert all(row["path_efficiency"] is None for row in control["rows"] if not row["success"])


def test_repeated_experiments_reproduce_scientific_metrics(tmp_path,small_config,suite):
    repeated = run_eval_suite(tmp_path/"repeated",small_config)
    assert all(verify_reproduction(suite,repeated).values())
    with pytest.raises(FileExistsError):
        run_eval_suite(suite,small_config)


def test_open_fails_and_camera_feedback_recovers_after_push(small_config):
    maze = generate_maze(rows=5,cols=5,seed=11)
    trained = train_q_learning(maze,episodes=400,seed=7,max_steps=300)
    open_row,_ = run_control_trial(maze,trained.q_values,small_config,
                                   condition="occlusion_push",seed=7,mode="open")
    closed,detail = run_control_trial(maze,trained.q_values,small_config,
                                     condition="occlusion_push",seed=7,mode="closed")
    assert not open_row["success"]
    assert closed["success"]
    assert closed["disturbance_recovered"]
    assert closed["recoveries"] >= 1
    assert closed["occluded_frames"] > 0
    assert any(t["reason"] == "pose_missing" and t["command"] == "STOP" for t in detail["telemetry"])
    assert detail["events"][0]["event"] == "push"
    again,_ = run_control_trial(maze,trained.q_values,small_config,
                               condition="occlusion_push",seed=7,mode="closed")
    assert _scientific_digest([closed]) == _scientific_digest([again])


def test_ground_truth_can_reject_camera_goal_confirmation(small_config):
    maze=generate_maze(rows=5,cols=5,seed=11)
    trained=train_q_learning(maze,episodes=400,seed=7,max_steps=300)
    row,_=run_control_trial(maze,trained.q_values,small_config,
                            condition="slip_drift_push",seed=2026,mode="closed")
    assert row["navigator_goal_confirmed"]
    assert not row["success"]
    assert row["reason"]=="false_goal_confirmation"
    assert row["path_efficiency"] is None


def test_aggregates_keep_failed_runs_and_null_efficiency():
    rows = [{"group":"x","success":True,"efficiency":1.0},
            {"group":"x","success":False,"efficiency":None}]
    result = aggregate_rows(rows,("group",),("efficiency",))[0]
    assert result["success_rate"] == .5
    assert result["failures"] == 1
    assert result["efficiency_n"] == 1


def test_no_real_logs_remain_pending_without_fabricated_metrics(tmp_path,suite):
    result = summarize_hil_or_real_logs(tmp_path/"missing",suite/"open_vs_closed_summary.json",tmp_path/"summary")
    assert result["status"] == "waiting_for_physical_experiment"
    assert result["rows"] == result["aggregate"] == result["gaps"] == []


def _export_fixture(suite: Path, *, outcome="goal_reached", provenance="phone_browser") -> dict:
    """Explicit unit-test input only; never saved as physical experiment evidence."""
    simulation=json.loads((suite/"open_vs_closed_summary.json").read_text(encoding="utf-8"))
    row=next(r for r in simulation["rows"] if r["mode"]=="closed" and r["condition"]=="clean")
    detail=json.loads((suite/"control_runs/5-clean-7-closed.json").read_text(encoding="utf-8"))
    return {"schema_version":2,"run_id":"UNIT_TEST_FIXTURE", "started_at":"2026-12-10T00:00:00+00:00",
            "outcome":outcome,"hardware_mode":"virtual_arena","capture_source":provenance,
            "maze_id":row["maze_id"],"maze":detail["maze"],"planner":"qlearning",
            "control_config":simulation["control_config"],"calibration":detail["calibration"],
            "run_metadata":{"condition":"clean","noise_seed":7,"protocol_id":simulation["protocol_id"]},
            "commands_sent":row["commands_sent"],"recoveries":row["recoveries"],
            "elapsed_s":row["elapsed_sim_s"],"frame_count":len(detail["telemetry"]),
            "telemetry":detail["telemetry"]}


def test_real_summary_matching_dedup_failures_and_invalid_logs(tmp_path,suite):
    logs=tmp_path/"logs"
    logs.mkdir()
    good=_export_fixture(suite)
    (logs/"success.json").write_text(json.dumps(good),encoding="utf-8")
    (logs/"copy.json").write_text(json.dumps(good),encoding="utf-8")
    failed={**good,"run_id":"UNIT_TEST_FAILURE","outcome":"failed"}
    (logs/"failed.json").write_text(json.dumps(failed),encoding="utf-8")
    (logs/"bad.json").write_text('{"schema_version":1}',encoding="utf-8")
    result=summarize_hil_or_real_logs(logs,suite/"open_vs_closed_summary.json",tmp_path/"out")
    assert len(result["rows"])==2
    assert len(result["issues"])==1
    assert result["aggregate"][0]["runs"]==2
    assert result["gaps"][0]["success_rate_gap"]==-.5


@pytest.mark.parametrize("change", [{"capture_source":"synthetic_fixture"},
    {"run_metadata":{}}, {"outcome":"running"}, {"commands_sent":-1}])
def test_unverified_or_mismatched_logs_do_not_create_comparison(tmp_path,suite,change):
    logs=tmp_path/"logs"
    logs.mkdir()
    (logs/"input.json").write_text(json.dumps({**_export_fixture(suite),**change}),encoding="utf-8")
    result=summarize_hil_or_real_logs(logs,suite/"open_vs_closed_summary.json",tmp_path/"out")
    assert not result["gaps"]
