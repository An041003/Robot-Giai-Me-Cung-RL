"""Hardware-agnostic transport API. This implementation never opens Serial/Wi-Fi."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from maze_robot.control.proportional import Command


class RobotTransport(Protocol):
    def send(self, command: Command) -> None: ...
    def stop(self) -> None: ...


@dataclass
class MockTransport:
    history: list[Command] = field(default_factory=list)

    def send(self, command: Command) -> None:
        if not isinstance(command, Command):
            # Preserve the frozen transport error contract used by callers/tests.
            raise ValueError("Invalid command")  # noqa: TRY004
        self.history.append(command)

    def stop(self) -> None:
        self.history.append(Command.STOP)
