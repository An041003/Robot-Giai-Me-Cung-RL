"""Safe, configurable robot transports for mock, shadow, Virtual Arena, Wi-Fi and Serial (M09).

Preserves the frozen `RobotTransport` / `MockTransport` contract in `hardware/transport.py`
while adding timed-pulse safety limits, dry-run logging, HTTP Wi-Fi (shared by Virtual Arena
and future ESP32 firmware), and gated Serial support configured via `configs/hardware.json`.
"""
from __future__ import annotations

import json
import logging
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from maze_robot.control.proportional import Command
from maze_robot.hardware.transport import MockTransport

logger = logging.getLogger(__name__)

VALID_MODES = frozenset({"mock", "shadow", "virtual_arena", "wifi", "serial"})
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True)
class TimedCommand:
    """Safety-bounded motion command with speed ratio and pulse duration."""

    command: Command
    speed_ratio: float = 0.45
    duration_s: float = 0.25
    seq: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.command, Command):
            raise ValueError("command must be a Command enum")  # noqa: TRY004
        if not math.isfinite(self.speed_ratio) or not (0.0 <= self.speed_ratio <= 1.0):
            raise ValueError("speed_ratio must be finite and in [0, 1]")
        if not math.isfinite(self.duration_s) or self.duration_s < 0.0:
            raise ValueError("duration_s must be finite and >= 0")
        if not isinstance(self.seq, int) or self.seq < 0:
            raise ValueError("seq must be a non-negative integer")

    def to_payload(self) -> dict[str, Any]:
        return {
            "cmd": self.command.value,
            "speed": round(self.speed_ratio, 4),
            "duration_ms": round(self.duration_s * 1000.0),
            "seq": self.seq,
        }


@dataclass(frozen=True)
class HardwareConfig:
    """Validated transport & safety configuration loaded from `configs/hardware.json`."""

    mode: str = "shadow"
    endpoint_url: str = "http://127.0.0.1:8765"
    serial_port: str = ""
    baud_rate: int = 115200
    timeout_s: float = 1.0
    max_speed_ratio: float = 0.6
    max_pulse_s: float = 0.6
    settle_time_s: float = 0.15
    hardware_enabled: bool = False
    command_map: dict[str, str] = field(
        default_factory=lambda: {
            "FORWARD": "F",
            "LEFT": "L",
            "RIGHT": "R",
            "STOP": "S",
        }
    )

    def __post_init__(self) -> None:
        if type(self.hardware_enabled) is not bool:
            raise ValueError("hardware_enabled must be a JSON boolean")
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unsupported hardware mode: {self.mode}")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        if not math.isfinite(self.max_speed_ratio) or not (0.0 < self.max_speed_ratio <= 1.0):
            raise ValueError("max_speed_ratio must be in (0, 1]")
        if not math.isfinite(self.max_pulse_s) or not (0.0 < self.max_pulse_s <= 5.0):
            raise ValueError("max_pulse_s must be in (0, 5.0]")
        if not math.isfinite(self.settle_time_s) or self.settle_time_s < 0.0:
            raise ValueError("settle_time_s must be finite and >= 0")
        if type(self.baud_rate) is not int or self.baud_rate <= 0:
            raise ValueError("baud_rate must be a positive integer")
        required_keys = {"FORWARD", "LEFT", "RIGHT", "STOP"}
        if (not (required_keys <= set(self.command_map) <= {c.value for c in Command})
                or any(not isinstance(v, str) or not v or not v.isascii()
                       or any(ch in v for ch in ",\r\n") for v in self.command_map.values())):
            raise ValueError("command_map requires valid non-empty ASCII tokens without separators")
        if self.mode in ("virtual_arena", "wifi"):
            parsed = urllib.parse.urlparse(self.endpoint_url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise ValueError("endpoint_url must be an HTTP(S) URL")
        if self.mode in ("wifi", "serial") and not self.hardware_enabled:
            raise ValueError(
                f"Mode '{self.mode}' requires hardware_enabled=true after safety checks"
            )
        if self.mode == "virtual_arena":
            host = (urllib.parse.urlparse(self.endpoint_url).hostname or "").lower()
            if host not in LOOPBACK_HOSTS:
                raise ValueError("virtual_arena mode only allows loopback endpoints")
        if self.mode == "serial" and not self.serial_port.strip():
            raise ValueError("serial_port is required when mode='serial'")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "endpoint_url": self.endpoint_url,
            "serial_port": self.serial_port,
            "baud_rate": self.baud_rate,
            "timeout_s": self.timeout_s,
            "max_speed_ratio": self.max_speed_ratio,
            "max_pulse_s": self.max_pulse_s,
            "settle_time_s": self.settle_time_s,
            "hardware_enabled": self.hardware_enabled,
            "command_map": dict(self.command_map),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HardwareConfig:
        if not isinstance(data, dict):
            raise ValueError("Hardware config must be a JSON object")  # noqa: TRY004
        try:
            raw_map = data.get(
                "command_map",
                {"FORWARD": "F", "LEFT": "L", "RIGHT": "R", "STOP": "S"},
            )
            return cls(
                mode=str(data.get("mode", "shadow")),
                endpoint_url=str(data.get("endpoint_url", "http://127.0.0.1:8765")),
                serial_port=str(data.get("serial_port", "")),
                baud_rate=int(data.get("baud_rate", 115200)),
                timeout_s=float(data.get("timeout_s", 1.0)),
                max_speed_ratio=float(data.get("max_speed_ratio", 0.6)),
                max_pulse_s=float(data.get("max_pulse_s", 0.6)),
                settle_time_s=float(data.get("settle_time_s", 0.15)),
                hardware_enabled=data.get("hardware_enabled", False),
                command_map={str(k): str(v) for k, v in dict(raw_map).items()},
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid hardware config: {exc}") from exc


def load_hardware_config(path: str | Path) -> HardwareConfig:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return HardwareConfig.from_dict(payload)


def _clamp_timed(
    command: Command | TimedCommand,
    *,
    max_speed_ratio: float,
    max_pulse_s: float,
    seq: int,
) -> TimedCommand:
    if isinstance(command, Command):
        if command == Command.STOP:
            return TimedCommand(Command.STOP, 0.0, 0.0, seq)
        return TimedCommand(
            command,
            speed_ratio=min(0.45, max_speed_ratio),
            duration_s=min(0.25, max_pulse_s),
            seq=seq,
        )
    if not isinstance(command, TimedCommand):
        raise ValueError("Invalid command")  # noqa: TRY004
    if command.command == Command.STOP:
        return TimedCommand(Command.STOP, 0.0, 0.0, seq)
    if command.speed_ratio > max_speed_ratio:
        raise ValueError(
            f"speed_ratio {command.speed_ratio} exceeds safety limit {max_speed_ratio}"
        )
    if command.duration_s > max_pulse_s:
        raise ValueError(
            f"duration_s {command.duration_s} exceeds safety limit {max_pulse_s}"
        )
    return TimedCommand(command.command, command.speed_ratio, command.duration_s, seq)


@dataclass
class ShadowTransport:
    """Dry-run transport: records timed commands and enforces safety limits without actuation."""

    max_speed_ratio: float = 0.6
    max_pulse_s: float = 0.6
    history: list[Command] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)
    _seq: int = 0

    def send(self, command: Command) -> None:
        self.send_timed(command)

    def send_timed(self, command: Command | TimedCommand) -> TimedCommand:
        self._seq += 1
        checked = _clamp_timed(
            command,
            max_speed_ratio=self.max_speed_ratio,
            max_pulse_s=self.max_pulse_s,
            seq=self._seq,
        )
        self.history.append(checked.command)
        self.records.append({"timestamp_s": time.time(), **checked.to_payload()})
        return checked

    def stop(self) -> None:
        self._seq += 1
        stop_cmd = TimedCommand(Command.STOP, 0.0, 0.0, self._seq)
        self.history.append(Command.STOP)
        self.records.append({"timestamp_s": time.time(), **stop_cmd.to_payload()})

    def close(self) -> None:
        self.stop()


class HttpWifiTransport:
    """HTTP JSON transport used identically by Virtual Robot Arena and ESP32 Wi-Fi robots."""

    def __init__(self, config: HardwareConfig) -> None:
        if config.mode not in ("virtual_arena", "wifi"):
            raise ValueError("HttpWifiTransport requires mode 'virtual_arena' or 'wifi'")
        self.config = config
        self.base_url = config.endpoint_url.rstrip("/")
        self.history: list[Command] = []
        self._seq = 0

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}

    def send(self, command: Command) -> None:
        self.send_timed(command)

    def send_timed(self, command: Command | TimedCommand) -> dict[str, Any]:
        self._seq += 1
        checked = _clamp_timed(
            command,
            max_speed_ratio=self.config.max_speed_ratio,
            max_pulse_s=self.config.max_pulse_s,
            seq=self._seq,
        )
        self.history.append(checked.command)
        try:
            response = self._post_json("/cmd", checked.to_payload())
            if not isinstance(response, dict) or response.get("error") or response.get("ok") is False:
                raise ValueError("Robot rejected command or returned an invalid response")
            return response
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        """Idempotent emergency STOP; never raises on transient link failure."""
        self._seq += 1
        self.history.append(Command.STOP)
        payload = TimedCommand(Command.STOP, 0.0, 0.0, self._seq).to_payload()
        try:
            self._post_json("/stop", payload)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            logger.warning("Emergency STOP HTTP post failed: %s", exc)

    def close(self) -> None:
        self.stop()


class SerialTransport:
    """Line-based pyserial transport (strictly gated behind hardware_enabled=True)."""

    def __init__(self, config: HardwareConfig, *, serial_module: Any | None = None) -> None:
        if config.mode != "serial" or not config.hardware_enabled:
            raise ValueError("SerialTransport requires mode='serial' and hardware_enabled=true")
        self.config = config
        self.history: list[Command] = []
        self._seq = 0
        if serial_module is None:
            import serial as pyserial

            serial_module = pyserial
        self._conn = serial_module.Serial(
            port=config.serial_port,
            baudrate=config.baud_rate,
            timeout=config.timeout_s,
            write_timeout=config.timeout_s,
        )

    def _format_line(self, cmd: TimedCommand) -> bytes:
        default_token = "B" if cmd.command == Command.BACKWARD else cmd.command.value
        token = self.config.command_map.get(cmd.command.value, default_token)
        duration_ms = round(cmd.duration_s * 1000.0)
        return f"{token},{cmd.speed_ratio:.2f},{duration_ms},{cmd.seq}\n".encode("ascii")

    def send(self, command: Command) -> None:
        self.send_timed(command)

    def send_timed(self, command: Command | TimedCommand) -> TimedCommand:
        self._seq += 1
        checked = _clamp_timed(
            command,
            max_speed_ratio=self.config.max_speed_ratio,
            max_pulse_s=self.config.max_pulse_s,
            seq=self._seq,
        )
        try:
            line = self._format_line(checked)
            if self._conn.write(line) != len(line):
                raise OSError("Incomplete serial command write")
            self._conn.flush()
        except Exception:
            self.stop()
            raise
        self.history.append(checked.command)
        return checked

    def stop(self) -> None:
        self._seq += 1
        stop_cmd = TimedCommand(Command.STOP, 0.0, 0.0, self._seq)
        self.history.append(Command.STOP)
        try:
            self._conn.write(self._format_line(stop_cmd))
            self._conn.flush()
        except OSError as exc:
            logger.warning("Emergency STOP serial write failed: %s", exc)

    def close(self) -> None:
        self.stop()
        try:
            self._conn.close()
        except OSError:
            pass


def build_transport(config: HardwareConfig) -> Any:
    """Instantiate the configured transport while preserving safe defaults."""
    if config.mode == "mock":
        return MockTransport()
    if config.mode == "shadow":
        return ShadowTransport(
            max_speed_ratio=config.max_speed_ratio,
            max_pulse_s=config.max_pulse_s,
        )
    if config.mode in ("virtual_arena", "wifi"):
        return HttpWifiTransport(config)
    if config.mode == "serial":
        return SerialTransport(config)
    raise ValueError(f"Unsupported mode: {config.mode}")
