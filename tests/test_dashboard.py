import importlib.util
import unittest
from pathlib import Path

HAS_UI = importlib.util.find_spec("streamlit") is not None
APP = Path(__file__).resolve().parents[1] / "src/maze_robot/app/dashboard.py"


@unittest.skipUnless(HAS_UI, "Install base dependencies for Streamlit AppTest")
class DashboardTest(unittest.TestCase):
    def make_app(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(APP), default_timeout=30).run()
        app.radio(key="workspace_view").set_value("Kiểm thử module").run()
        self.assertEqual(len(app.exception), 0)
        return app

    def test_simulator_keeps_position_between_steps_and_resets(self):
        app = self.make_app()
        app.selectbox(key="sim_action").set_value("RIGHT").run()
        app.button(key="sim_go").click().run()
        self.assertEqual(app.session_state.sim_env.position, (1, 2))
        app.button(key="sim_go").click().run()
        self.assertEqual(app.session_state.sim_env.position, (1, 3))
        app.button(key="sim_reset").click().run()
        self.assertEqual(app.session_state.sim_env.position, (1, 1))
        self.assertEqual(len(app.exception), 0)

    def test_train_replay_integrate_and_benchmark(self):
        app = self.make_app()
        app.sidebar.text_area[0].set_value("#####\n#S.G#\n#####").run()
        next(widget for widget in app.slider if widget.label == "Training episodes").set_value(100)
        app.button(key="rl_go").click().run()
        self.assertEqual(len(app.exception), 0)
        training = app.session_state.rl_current[1]
        self.assertEqual(len(training.history), 100)
        self.assertTrue(any(metric.label == "Greedy evaluation" and metric.value == "PASS"
                            for metric in app.metric))
        next(widget for widget in app.radio if widget.label == "Nguồn route").set_value("Q-Learning")
        app.button(key="integration_go").click().run()
        self.assertTrue(any(metric.label == "Closed-loop mock" and metric.value == "PASS"
                            for metric in app.metric))
        app.checkbox[0].set_value(True)
        app.button(key="integration_go").click().run()
        self.assertTrue(any(metric.label == "Closed-loop mock" and metric.value == "FAIL"
                            for metric in app.metric))
        app.text_input[0].set_value("7,42")
        next(widget for widget in app.number_input if widget.label == "Benchmark episodes").set_value(50)
        app.button(key="benchmark_go").click().run()
        self.assertEqual(len(app.session_state.benchmark_current[1]), 6)
        self.assertEqual(len(app.exception), 0)
        app.sidebar.text_area[0].set_value("SG").run()
        self.assertTrue(any("Bản đồ đã đổi" in info.value for info in app.info))

    def test_invalid_maze_reports_error(self):
        app = self.make_app()
        app.sidebar.text_area[0].set_value("S.X").run()
        self.assertGreater(len(app.error), 0)
        self.assertEqual(len(app.exception), 0)

    def test_generated_maze_and_no_path_benchmark(self):
        app = self.make_app()
        app.radio(key="map_source").set_value("Sinh theo seed").run()
        self.assertEqual(app.session_state.sim_env.maze.rows, 9)
        self.assertEqual(len(app.exception), 0)
        app.radio(key="map_source").set_value("ASCII").run()
        app.sidebar.text_area[0].set_value("S#G").run()
        app.button(key="benchmark_go").click().run()
        self.assertTrue(all(row["reason"] == "no_path"
                            for row in app.session_state.benchmark_current[1]))
        self.assertEqual(len(app.exception), 0)
