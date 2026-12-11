"""Gymnasium adapter + optional Pygame window; no real robot commands."""
from __future__ import annotations

import math
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from maze_robot.core.maze import Action, MazeMap, step_maze


class MazeEnv(gym.Env):
    metadata: ClassVar[dict[str, Any]] = {
        "render_modes": ["rgb_array", "human"], "render_fps": 8,
    }

    def __init__(self, maze: MazeMap, *, max_steps: int = 100, render_mode: str | None = None,
                 cell_size: int = 48, wall_penalty: float = -5.0) -> None:
        super().__init__()
        if (type(max_steps) is not int or max_steps < 1
                or type(cell_size) is not int or cell_size < 8):
            raise ValueError("max_steps must be >=1 and cell_size >=8")
        if not math.isfinite(wall_penalty) or wall_penalty > 0:
            raise ValueError("wall_penalty must be finite and <=0")
        if render_mode not in (None, "rgb_array", "human"):
            raise ValueError("unsupported render_mode")
        self.maze = maze
        self.max_steps = max_steps
        self.wall_penalty = wall_penalty
        self.render_mode = render_mode
        self.cell_size = cell_size
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.MultiDiscrete([maze.rows, maze.cols])
        self.position = maze.start
        self.steps_taken = 0
        self._done = maze.start == maze.goal
        self._window: Any = None
        self._clock: Any = None

    def _observation(self) -> np.ndarray:
        return np.asarray(self.position, dtype=np.int64)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.position = self.maze.start
        self.steps_taken = 0
        self._done = self.maze.start == self.maze.goal
        if self.render_mode == "human":
            self.render()
        return self._observation(), {"collided": False}

    def step(self, action: int):
        if self._done:
            raise RuntimeError("Episode finished; call reset")
        if not self.action_space.contains(action):
            raise ValueError("Invalid action")
        result = step_maze(self.maze, self.position, Action(int(action)),
                           self.steps_taken, max_steps=self.max_steps,
                           wall_penalty=self.wall_penalty)
        self.steps_taken += 1
        self.position = result.position
        self._done = result.terminated or result.truncated
        if self.render_mode == "human":
            self.render()
        return (self._observation(), result.reward, result.terminated,
                result.truncated, {"collided": result.collided, "steps": self.steps_taken})

    def render(self):
        """RGB array for Streamlit/test; human mode opens a Pygame window."""
        c = self.cell_size
        frame = np.full((self.maze.rows * c, self.maze.cols * c, 3), 245, dtype=np.uint8)
        for row in range(self.maze.rows):
            for col in range(self.maze.cols):
                if self.maze.walls[row][col]:
                    frame[row*c:(row+1)*c, col*c:(col+1)*c] = (40, 48, 62)
                else:
                    frame[row*c:row*c+1, col*c:(col+1)*c] = (210, 210, 210)
                    frame[row*c:(row+1)*c, col*c:col*c+1] = (210, 210, 210)
        for location, color in ((self.maze.goal, (220, 80, 75)),
                                (self.maze.start, (77, 170, 100)),
                                (self.position, (50, 115, 230))):
            r, cl = location
            pad = max(3, c // 5)
            frame[r*c+pad:(r+1)*c-pad, cl*c+pad:(cl+1)*c-pad] = color
        if self.render_mode == "human":
            import pygame  # Imported only when the display is requested.
            if self._window is None:
                pygame.init()
                self._window = pygame.display.set_mode((self.maze.cols*c, self.maze.rows*c))
                pygame.display.set_caption("Maze Robot • Simulator (phím đóng cửa sổ để thoát)")
                self._clock = pygame.time.Clock()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close()
                    raise KeyboardInterrupt("Simulator window closed")
            image = pygame.surfarray.make_surface(np.swapaxes(frame, 0, 1))
            self._window.blit(image, (0, 0))
            pygame.display.flip()
            self._clock.tick(self.metadata["render_fps"])
        return frame

    def close(self):
        if self._window is not None:
            import pygame
            pygame.display.quit()
            self._window = None
            self._clock = None
