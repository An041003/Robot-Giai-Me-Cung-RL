import math
import unittest

from maze_robot.control.proportional import Command, Pose2D, decide_control
from maze_robot.hardware.transport import MockTransport


class ControlTest(unittest.TestCase):
    def test_forward(self):
        self.assertEqual(decide_control(Pose2D(0, 0, 0), (1, 0)).command, Command.FORWARD)

    def test_turn_left(self):
        self.assertEqual(decide_control(Pose2D(0, 0, 0), (0, 1)).command, Command.LEFT)

    def test_turn_right(self):
        self.assertEqual(decide_control(Pose2D(0, 0, 0), (0, -1)).command, Command.RIGHT)

    def test_reached(self):
        out = decide_control(Pose2D(0, 0, 0), (0.01, 0))
        self.assertEqual((out.command, out.reason), (Command.STOP, "target_reached"))

    def test_stale_or_missing_safe_stop(self):
        self.assertEqual(decide_control(None, (1, 0)).command, Command.STOP)
        self.assertEqual(decide_control(Pose2D(0, 0, 0, 0.9), (1, 0)).reason,
                         "pose_stale")
        self.assertEqual(decide_control(Pose2D(math.nan, 0, 0), (1, 0)).command,
                         Command.STOP)

    def test_mock_transport(self):
        t = MockTransport()
        t.send(Command.FORWARD)
        t.stop()
        self.assertEqual(t.history, [Command.FORWARD, Command.STOP])
        with self.assertRaises(ValueError):
            t.send("RAW")

    def test_nonfinite_configuration_rejected(self):
        for field in ("position_tolerance_m", "heading_tolerance_rad", "max_pose_age_s"):
            for value in (math.nan, math.inf, -math.inf, 0):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    decide_control(Pose2D(0, 0, 0), (1, 0), **{field: value})
