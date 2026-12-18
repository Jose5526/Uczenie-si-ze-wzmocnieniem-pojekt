"""Check the connection with TrackMania 2020: read telemetry and drive.

Before running: TrackMania open, Openplanet with the TrackmaniaRL Connect
plugin (School Mode), a local map loaded and the car visible at the start.

    python experiments/test_connection.py read          # only read telemetry
    python experiments/test_connection.py drive         # read + short drive
    python experiments/test_connection.py drive --backend gamepad

After ``drive`` starts you have 3 s to click into the TrackMania window
(keyboard input goes to the active window). The script then drives a short
scripted sequence, logs every telemetry frame to results/ and checks that
the game reacted to the inputs.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tm_interface import ACTION_NAMES, ACTIONS, FIELDS, TrackmaniaInterface  # noqa: E402

# (action name, duration [s]) - scripted test drive
DRIVE_SEQUENCE = [
    ("gaz+prosto", 3.0),
    ("gaz+lewo", 1.0),
    ("gaz+prawo", 1.0),
    ("hamulec+prosto", 2.0),
    ("luz+prosto", 1.0),
]
CONTROL_HZ = 10


def log_path(mode: str) -> Path:
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    return out / f"telemetry_{mode}_{datetime.now():%Y%m%d_%H%M%S}.csv"


def print_state(s, action: str = "") -> None:
    print(f"t={s.race_time_ms / 1000:6.2f}s  v={s.speed_kmh:6.1f} km/h  "
          f"pos=({s.pos_x:7.1f},{s.pos_y:6.1f},{s.pos_z:7.1f})  "
          f"cp={int(s.checkpoints)}  input: steer={s.input_steer:+.2f} "
          f"gas={s.input_gas:.2f} brake={int(s.input_brake)}  "
          f"skipped={s.skipped_frames}  {action}")


def run_read(tm: TrackmaniaInterface, seconds: float, writer) -> list:
    states = []
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        s = tm.read_state()
        states.append(s)
        writer.writerow(["", *s.values.tolist()])
        print_state(s)
        time.sleep(1 / CONTROL_HZ)
    return states


def run_drive(tm: TrackmaniaInterface, writer) -> list[tuple[str, object]]:
    print("Kliknij w okno TrackMania - start za 3 s...")
    time.sleep(3)
    log = []
    try:
        for name, duration in DRIVE_SEQUENCE:
            action = ACTION_NAMES.index(name)
            steps = int(duration * CONTROL_HZ)
            for _ in range(steps):
                t0 = time.monotonic()
                tm.apply_action(action)
                s = tm.read_state()
                log.append((name, s))
                writer.writerow([name, *s.values.tolist()])
                print_state(s, name)
                time.sleep(max(0.0, 1 / CONTROL_HZ - (time.monotonic() - t0)))
    finally:
        tm.release()
    return log


def check_drive(log) -> bool:
    """Simple checks that inputs reached the game and the car reacted."""
    by_action: dict[str, list] = {}
    for name, s in log:
        by_action.setdefault(name, []).append(s)
    gas = by_action["gaz+prosto"]
    brake = by_action["hamulec+prosto"]
    left, right = by_action["gaz+lewo"], by_action["gaz+prawo"]
    checks = {
        "gaz zwiększa prędkość": gas[-1].speed > gas[0].speed + 1.0,
        "gra widzi wciśnięty gaz": max(s.input_gas for s in gas) > 0.5,
        "skręt w lewo widoczny w input_steer": min(s.input_steer for s in left) < -0.3,
        "skręt w prawo widoczny w input_steer": max(s.input_steer for s in right) > 0.3,
        "hamulec zmniejsza prędkość": brake[-1].speed < brake[0].speed,
        "gra widzi hamulec": max(s.input_brake for s in brake) > 0.5,
    }
    print("\nWyniki testu:")
    for name, ok in checks.items():
        print(f"  [{'OK' if ok else 'BŁĄD'}] {name}")
    return all(checks.values())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["read", "drive"])
    p.add_argument("--backend", choices=["keyboard", "gamepad"], default="keyboard")
    p.add_argument("--seconds", type=float, default=5.0, help="czas odczytu w trybie read")
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--restart", action="store_true", help="restart przejazdu na końcu")
    args = p.parse_args()

    print("Akcje agenta:", ", ".join(f"{i}={n}" for i, n in enumerate(ACTION_NAMES)))
    assert len(ACTIONS) == 9
    path = log_path(args.mode)
    with open(path, "w", newline="") as f, \
            TrackmaniaInterface(backend=args.backend, port=args.port) as tm:
        writer = csv.writer(f)
        writer.writerow(["action", *FIELDS])
        if args.mode == "read":
            states = run_read(tm, args.seconds, writer)
            ok = len(states) > 0
            print(f"\nOdebrano {len(states)} klatek telemetrii.")
        else:
            ok = check_drive(run_drive(tm, writer))
        if args.restart:
            tm.restart()
    print(f"Log zapisany: {path.relative_to(ROOT)}")
    print("POŁĄCZENIE DZIAŁA" if ok else "SĄ PROBLEMY - zobacz powyżej")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
