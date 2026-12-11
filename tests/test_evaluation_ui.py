"""AppTest checks for real artifact loading and visible errors in the M08 UI."""
import json
import shutil
from pathlib import Path

from streamlit.testing.v1 import AppTest


def _app(project: Path):
    return AppTest.from_string(
        "from pathlib import Path\nfrom maze_robot.app.workbench import render_evaluation\n"
        f"render_evaluation(Path({str(project)!r}))",default_timeout=30).run()


def test_evaluation_empty_and_corrupt_artifacts_show_clear_status(tmp_path):
    app=_app(tmp_path)
    assert not app.exception
    assert any("Chưa có bộ thực nghiệm" in message.value for message in app.info)
    root=tmp_path/"artifacts/thesis_eval"
    root.mkdir(parents=True)
    (root/"manifest.json").write_text(json.dumps({"schema_version":1,"mode":"wrong"}),encoding="utf-8")
    app=_app(tmp_path)
    assert not app.exception
    assert any("Chưa thể xác minh" in message.value for message in app.error)


def test_evaluation_loads_verified_tables_and_detects_tampered_csv(tmp_path):
    # Reuse measured artifacts, or run the real reduced suite in a fresh checkout.
    source=Path(__file__).resolve().parents[1]/"artifacts/thesis_eval"
    if not (source/"manifest.json").exists():
        source=source.parent/"preflight_eval_20261210"
    if not (source/"manifest.json").exists():
        from maze_robot.app.hil_eval import read_eval_config, run_eval_suite
        cfg=read_eval_config()
        cfg.update(sizes=[5,7],maze_seeds=[11],training_seeds=[7],noise_seeds=[7],
                   vision_positions=1,vision_headings_deg=[0])
        cfg["training"]["episodes"]=400
        source=run_eval_suite(tmp_path/"measured_source",cfg)
    target=tmp_path/"artifacts/thesis_eval"
    target.mkdir(parents=True)
    manifest=json.loads((source/"manifest.json").read_text(encoding="utf-8"))
    for name in ("manifest.json", "config.json", "multi_size_aggregate.csv", "multi_size_summary.csv",
        "qlearning_history.csv", "open_vs_closed.csv", "open_vs_closed_summary.json",
        "vision_accuracy.csv", "vision_accuracy_summary.json",
        "fig1_algo_comparison.png", "fig2_qlearning_curves.png",
        "fig3_open_vs_closed.png", "fig4_vision_error.png"):
        shutil.copyfile(source/name,target/name)
    app=_app(tmp_path)
    assert not app.exception
    assert not app.error
    assert app.metric[0].value==str(manifest["counts"]["algorithm_evaluations"])
    assert len(app.dataframe)==2
    app.selectbox(key="wb_eval_size").set_value(int(app.selectbox[0].options[-1])).run()
    assert not app.exception
    (target/"multi_size_aggregate.csv").write_text("tampered",encoding="utf-8")
    app=_app(tmp_path)
    assert not app.exception
    assert any("Hash không khớp" in message.value for message in app.error)
