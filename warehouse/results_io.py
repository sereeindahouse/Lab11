"""results/ хавтас руу CSV бичих туслах.

Хугацааны багана (мс, speedup) ажиллуулах бүрт өөрчлөгддөг. Тиймээс тэдгээрийг
`<нэр>_timing.csv` руу салгаж, үндсэн CSV-г seed=42 үед яг ижил гаргана.
"""
from __future__ import annotations

import csv
from pathlib import Path

TIMING_COLS = frozenset({"astar_ms_median", "bfs_ms_median", "plan_ms_median",
                         "astar_ms", "vi_ms", "speedup"})


def write_csv(path: Path, rows: list[dict]) -> None:
    """Dict жагсаалтыг utf-8 CSV-д бичнэ."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def split_timing(rows: list[dict], key_cols: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    """Мөр бүрийг (хугацаагүй мөр, key_cols + хугацааны багана) хоёр болгон хуваана."""
    stable = [{k: v for k, v in r.items() if k not in TIMING_COLS} for r in rows]
    timing = [{**{k: r[k] for k in key_cols},
               **{k: v for k, v in r.items() if k in TIMING_COLS}} for r in rows]
    return stable, timing


def write_split(path: Path, rows: list[dict], key_cols: tuple[str, ...] = ("map",)) -> None:
    """Хугацаагүй багануудыг `path`, хугацааг `<path>_timing.csv` руу бичнэ."""
    stable, timing = split_timing(rows, key_cols)
    write_csv(path, stable)
    write_csv(path.with_name(f"{path.stem}_timing.csv"), timing)
