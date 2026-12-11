import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


class CLITest(unittest.TestCase):
    def run_cli(self, *args):
        env = {**os.environ, "PYTHONPATH": str(PROJECT / "src"), "PYTHONIOENCODING": "utf-8"}
        return subprocess.run([sys.executable, "-m", "maze_robot", *map(str, args)],
                              check=False, cwd=PROJECT, env=env, text=True, encoding="utf-8",
                              capture_output=True, timeout=30)

    def test_generate_train_save_load_evaluate(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            generated = folder / "generated.txt"
            output = self.run_cli("generate", "--rows", 5, "--cols", 7,
                                  "--seed", 7, "--output", generated)
            self.assertEqual(output.returncode, 0, output.stderr)
            self.assertTrue(generated.exists())
            maze = folder / "small.txt"
            maze.write_text("S.G", encoding="utf-8")
            policy = folder / "policy.json"
            trained = self.run_cli("train", "--maze", maze, "--episodes", 400,
                                  "--policy", policy, "--output", folder / "logs")
            self.assertEqual(trained.returncode, 0, trained.stderr)
            trained_data = json.loads(trained.stdout)
            self.assertTrue(trained_data["evaluation"]["success"])
            evaluated = self.run_cli("evaluate", "--policy", policy, "--maze", maze)
            self.assertEqual(evaluated.returncode, 0, evaluated.stderr)
            result = json.loads(evaluated.stdout)
            self.assertEqual(result["route"], [[0, 0], [0, 1], [0, 2]])
            maze.write_text("SG.", encoding="utf-8")
            mismatch = self.run_cli("evaluate", "--policy", policy, "--maze", maze)
            self.assertEqual(mismatch.returncode, 2)
            self.assertIn("different maze", mismatch.stderr)

    def test_batch_writes_every_maze_seed_run(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            config = folder / "config.json"
            config.write_text(json.dumps({"maze": {"rows": 5, "cols": 5},
                                          "maze_seeds": [1, 2], "training_seeds": [7, 42],
                                          "training": {"episodes": 20, "max_steps": 30}}))
            result = self.run_cli("benchmark", "--config", config, "--output", folder / "runs")
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(result.stdout)
            destination = Path(data["output"])
            self.assertEqual(len(list(destination.glob("*/report.json"))), 4)
            self.assertEqual(len((destination / "summary.csv").read_text().splitlines()), 13)
