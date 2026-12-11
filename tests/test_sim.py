import os
import unittest
from unittest.mock import patch

try:
    from maze_robot.sim.gym_env import MazeEnv
except ImportError:
    MazeEnv = None
from maze_robot.core.maze import Action, MazeMap


@unittest.skipUnless(MazeEnv is not None, "Install gymnasium & numpy to run simulator tests")
class SimulatorTest(unittest.TestCase):
    def setUp(self):
        self.maze = MazeMap.from_ascii("#####\n#S.G#\n#####")

    def test_gymnasium_contract(self):
        env = MazeEnv(self.maze, max_steps=2, render_mode="rgb_array")
        obs, info = env.reset(seed=42)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(len(env.step(Action.RIGHT)), 5)
        obs, rew, term, trunc, info = env.step(Action.RIGHT)
        self.assertTrue(term)
        self.assertFalse(trunc)
        self.assertEqual(rew, 100)
        self.assertFalse(info["collided"])
        self.assertEqual(env.render().shape, (3 * 48, 5 * 48, 3))
        env.close()

    def test_wall_and_truncation(self):
        env = MazeEnv(self.maze, max_steps=1)
        env.reset(seed=0)
        obs, reward, terminated, truncated, info = env.step(Action.UP)
        self.assertEqual(tuple(obs), self.maze.start)
        self.assertEqual(reward, -6)
        self.assertTrue(info["collided"])
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        with self.assertRaises(RuntimeError):
            env.step(Action.RIGHT)

    def test_human_render_and_window_close_with_dummy_display(self):
        with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"}):
            import pygame
            env = MazeEnv(self.maze, render_mode="human")
            try:
                env.reset(seed=42)
                self.assertIsNotNone(pygame.display.get_surface())
                pygame.event.post(pygame.event.Event(pygame.QUIT))
                with self.assertRaises(KeyboardInterrupt):
                    env.render()
            finally:
                env.close()
                pygame.quit()

    def test_start_at_goal_requires_reset_or_new_map(self):
        maze = MazeMap(((False,),), (0, 0), (0, 0))
        env = MazeEnv(maze)
        env.reset(seed=42)
        with self.assertRaises(RuntimeError):
            env.step(Action.RIGHT)

    def test_configured_reward_matches_training_contract(self):
        env = MazeEnv(self.maze, wall_penalty=-2)
        env.reset(seed=42)
        _, reward, _, _, info = env.step(Action.UP)
        self.assertTrue(info["collided"])
        self.assertEqual(reward, -3)
