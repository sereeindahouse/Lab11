
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from warehouse.generate import bfs_len, random_map, serpentine, shelves

MAPS = ROOT / "maps"

HAND_5 = {
    "m05_a": ["S....",
              ".##..",
              ".##..",
              "...#.",
              "....G"],
    "m05_b": ["S.#.G",
              "..#.#",
              "..#..",
              "..#..",
              "....."],
    "m05_c": ["S....",
              "####.",
              "...#.",
              ".#G#.",
              "....."],
}

NO_PATH = ["S..#.",
           "...#.",
           "...##",
           "....#",
           "...#G"]


def write(name: str, rows) -> None:
    text = "\n".join("".join(r) for r in rows) + "\n"
    (MAPS / f"{name}.txt").write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    MAPS.mkdir(exist_ok=True)
    for name, rows in HAND_5.items():
        write(name, rows)
    for n in (10, 15, 20, 25, 30):
        write(f"m{n}_a", shelves(n))
        write(f"m{n}_b", serpentine(n))
        write(f"m{n}_c", random_map(n, 0.25, seed=42))
    write("no_path", NO_PATH)
    for f in sorted(MAPS.glob("*.txt")):
        rows = f.read_text(encoding="utf-8").split()
        print(f"{f.stem:8s} {len(rows[0])}x{len(rows)}  BFS богино зам = {bfs_len(rows)}")


if __name__ == "__main__":
    sys.exit(main())
