import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from maze_robot.app.experiments import run_experiment, write_experiment
from maze_robot.app.run_store import discover_runs
from maze_robot.core.maze import MazeMap
from maze_robot.rl.qlearning import TrainingConfig


class WorkbenchTest(unittest.TestCase):
    def make_app(self, project):
        script = ("from pathlib import Path\n"
                  "from maze_robot.app.workbench import render_workbench\n"
                  f"render_workbench(Path({str(project)!r}))")
        app = AppTest.from_string(script, default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        return app

    def submit(self, app):
        next(button for button in app.button if button.key
             and button.key.startswith("FormSubmitter:wb_trial_form")).click().run()
        self.assertEqual(len(app.exception), 0)

    def test_empty_project_train_save_reload_and_retest(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            app = self.make_app(project)
            self.assertEqual(app.metric[0].value, "0")
            app.number_input(key="wb_episodes").set_value(100)
            app.text_input(key="wb_seeds").set_value("7,42")
            self.submit(app)
            runs, issues = discover_runs(project / "artifacts/experiments")
            self.assertEqual((len(runs), issues), (2, []))
            self.assertEqual(app.metric[0].value, "2")
            selected = app.session_state.wb_selected_run
            app.button(key="wb_saved_next").click().run()
            self.assertTrue(any(slider.label == "Bước hiện tại" and slider.value == 1
                                for slider in app.slider))
            app.button(key="wb_evaluate_saved").click().run()
            self.assertTrue(app.session_state.wb_retest[1]["success"])
            app.checkbox(key="wb_retest_stale").set_value(True)
            app.button(key="wb_mock_saved").click().run()
            self.assertEqual(app.session_state.wb_retest[2]["reason"], "pose_stale")
            self.assertEqual(app.session_state.wb_selected_run, selected)
            reloaded = self.make_app(project)
            self.assertEqual(reloaded.metric[0].value, "2")
            self.assertEqual(len(app.exception), 0)

    def test_invalid_seed_does_not_write_and_no_path_is_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            app = self.make_app(project)
            app.text_input(key="wb_seeds").set_value("7,7")
            self.submit(app)
            self.assertGreater(len(app.error), 0)
            self.assertEqual(discover_runs(project / "artifacts/experiments"), ([], []))
            app.radio(key="wb_trial_source").set_value("Nhập ASCII").run()
            app.text_area(key="wb_ascii").set_value("S#G")
            app.text_input(key="wb_seeds").set_value("42")
            app.number_input(key="wb_episodes").set_value(2)
            self.submit(app)
            runs, _ = discover_runs(project / "artifacts/experiments")
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0].q_learning.reason, "no_path")
            self.assertEqual(app.metric[2].value, "0/1")
            self.assertFalse((runs[0].directory / "policy.json").exists())

    def test_filters_include_failed_runs_and_invalid_ascii_reports_error(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            for text in ("S.G", "S#G"):
                maze = MazeMap.from_ascii(text)
                write_experiment(project / "artifacts/experiments", maze,
                    run_experiment(maze, TrainingConfig(episodes=100, seed=7)))
            app = self.make_app(project)
            self.assertEqual(app.metric[2].value, "1/2")
            app.selectbox(key="wb_filter_result").set_value("Chưa đạt").run()
            self.assertEqual(len(app.selectbox(key="wb_selected_run").options), 1)
            app.radio(key="wb_trial_source").set_value("Nhập ASCII").run()
            app.text_area(key="wb_ascii").set_value("S.X")
            self.submit(app)
            self.assertGreater(len(app.error), 0)
            self.assertEqual(len(discover_runs(project / "artifacts/experiments")[0]), 2)
