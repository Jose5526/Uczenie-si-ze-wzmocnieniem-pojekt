import argparse
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tm_interface import TrackmaniaInterface
from track_line import TrackLine, calibrate_sigma


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("name", help="nazwa mapy, np. moja_mapa")
    args = p.parse_args()
    out = ROOT / "results" / "maps"
    out.mkdir(parents=True, exist_ok=True)
    tm = TrackmaniaInterface()
    tm.connect()
    rows = []
    print("Zrestartuj przejazd (Delete) i przejedź mapę do mety. Ctrl+C przerywa.")
    try:
        while True:
            s = tm.read_state()
            if s.race_time_ms <= 0:
                if rows:
                    print("Przejazd zrestartowany - zaczynam nagrywanie od nowa.")
                    rows = []
                time.sleep(0.01)
                continue
            rows.append([s.pos_x, s.pos_z, s.dir_x, s.dir_z, s.input_steer, s.speed])
            if len(rows) % 50 == 0:
                print(
                    f"  {len(rows)} próbek, czas {s.race_time_ms / 1000:.1f} s, {s.speed_kmh:.0f} km/h"
                )
            if s.is_finished:
                print("Meta!")
                break
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("Przerwano.")
    finally:
        tm.telemetry.close()
    if len(rows) < 50:
        print("Za mało danych - nagraj cały przejazd jeszcze raz.")
        return 1
    d = np.array(rows)
    sigma = calibrate_sigma(d[:, 2], d[:, 3], d[:, 4], d[:, 5])
    line = TrackLine.from_recording(d[:, 0], d[:, 1], sigma)
    path = out / f"{args.name}_line.npz"
    line.save(path)
    np.save(out / f"{args.name}_raw.npy", d)
    print(
        f"Zapisano linię trasy: {path.relative_to(ROOT)}  (długość {line.length:.0f} m, {len(line.points)} punktów, sigma={sigma:+.0f})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
