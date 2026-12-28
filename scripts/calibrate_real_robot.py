"""Manual physical speed calibration. Every motor pulse requires an explicit confirmation."""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from dataclasses import replace
from pathlib import Path

from maze_robot.control.proportional import Command
from maze_robot.hardware.transports import HttpWifiTransport, TimedCommand, load_hardware_config


def control_from_measurements(
    control: dict, *, distance_cm: float, right_degrees: float, left_degrees: float,
    speed_ratio: float = .45,
) -> dict:
    values = (distance_cm, right_degrees, left_degrees, speed_ratio)
    if not all(math.isfinite(v) and v > 0 for v in values) or speed_ratio > 1:
        raise ValueError('Measurements must be finite and positive; speed ratio must be <= 1')
    result = dict(control)
    result.update(linear_speed_estimate_mps=(distance_cm / 100) / (.5 * speed_ratio),
                  angular_speed_estimate_rps=math.radians((right_degrees + left_degrees) / 2)
                  / (.36 * speed_ratio))
    return result


def _read_positive(prompt: str) -> float:
    value = float(input(prompt))
    if not math.isfinite(value) or value <= 0:
        raise ValueError('So do phai huu han va > 0')
    return value


def measure_pulse(transport: HttpWifiTransport, cmd: Command, duration: float,
                  speed: float, *, confirm=input, sleep=time.sleep) -> bool:
    answer = confirm(f'{cmd.value} {duration*1000:.0f} ms: dat xe o vung trong; go CHAY de xac nhan: ')
    if answer.strip() != 'CHAY':
        return False
    try:
        transport.send_timed(TimedCommand(cmd, speed, duration))
        sleep(duration + transport.config.settle_time_s)
    finally:
        transport.stop()
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hardware', default='configs/hardware_esp8266.local.json')
    parser.add_argument('--eval-config', default='configs/real_robot_9x9.json')
    parser.add_argument('--speed', type=float, default=.45)
    parser.add_argument('--dry-run', action='store_true', help='Calculate only; no network or motor access')
    parser.add_argument('--distance-cm', type=float)
    parser.add_argument('--right-degrees', type=float)
    parser.add_argument('--left-degrees', type=float)
    args = parser.parse_args()
    control = json.loads(Path(args.eval_config).read_text(encoding='utf-8'))['control']
    if not math.isfinite(args.speed) or not 0 < args.speed <= .65:
        parser.error('--speed must be in (0, 0.65]')
    if args.dry_run:
        if None in (args.distance_cm, args.right_degrees, args.left_degrees):
            parser.error('--dry-run requires all three measured values; no values are invented')
        distance, right, left = args.distance_cm, args.right_degrees, args.left_degrees
    else:
        cfg = load_hardware_config(args.hardware)
        if cfg.mode != 'wifi' or not cfg.hardware_enabled:
            parser.error('Requires explicitly enabled Wi-Fi hardware config')
        if cfg.max_pulse_s < .5 or cfg.max_speed_ratio < args.speed:
            parser.error('Calibration pulses exceed hardware safety limits')
        # Bound calibration requests independently of a permissive user config.
        cfg = replace(cfg, max_pulse_s=min(.6, cfg.max_pulse_s),
                      max_speed_ratio=min(.65, cfg.max_speed_ratio))
        transport = HttpWifiTransport(cfg)
        try:
            with urllib.request.urlopen(cfg.endpoint_url.rstrip('/')+'/health',
                                        timeout=cfg.timeout_s) as response:
                health = json.load(response)
            if not isinstance(health, dict) or health.get('ok') is not True:
                raise ValueError('Robot health check failed')
            transport.stop()
            readings = []
            for cmd, duration, prompt in [
                (Command.FORWARD, .5, 'Quang duong thuc (cm): '),
                (Command.RIGHT, .36, 'Goc quay RIGHT thuc (do, so duong): '),
                (Command.LEFT, .36, 'Goc quay LEFT thuc (do, so duong): '),
            ]:
                if not measure_pulse(transport, cmd, duration, args.speed):
                    print('Da huy; khong phat lenh chuyen dong tiep theo.')
                    return
                readings.append(_read_positive(prompt))
            distance, right, left = readings
        finally:
            transport.close()
    result = control_from_measurements(control, distance_cm=distance, right_degrees=right,
                                       left_degrees=left, speed_ratio=args.speed)
    # Do not silently overwrite initial estimates; operator reviews these measurements.
    print(json.dumps({'control': result}, indent=2))
    print('Gia tri la uoc luong cuc bo tai toc do da do; PWM firmware khong tuyen tinh.')
    if abs(right-left) / max(right,left) > .15:
        print('LEFT/RIGHT lech >15%; can can chinh PWM va do lai truoc khi AUTO.')


if __name__ == '__main__':
    main()
