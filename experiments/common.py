import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"


def line_path(map_name: str) -> Path:
    p = RESULTS / "maps" / f"{map_name}_line.npz"
    if not p.exists():
        sys.exit(
            f"Brak {p.relative_to(ROOT)} - najpierw: python experiments/record_line.py {map_name}"
        )
    return p


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
