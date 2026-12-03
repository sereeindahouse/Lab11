"""Зураглал үүсгэгч — 3 төрөл, параметртэй.

  a — тавиурын эгнээ: тавиурын өргөн (багана), урт (мөр), хөндлөн гарцтай
  b — могой хэлбэр: босоо хана, нүх нь ээлжлэн доод/дээд талд, коридорын өргөнтэй
  c — санамсаргүй саад: нүд бүр `density` магадлалтай саад, зам байгааг BFS-ээр шалгана

scripts/make_maps.py ба Streamlit демо (app.py) хоёулаа үүнийг ашиглана.
Анхдагч параметрүүд нь maps/ доторх m10_*, m20_* зураглалыг яг хэвээр нь гаргана.
"""
from __future__ import annotations

import random
from collections import deque

Grid = list[list[str]]


def _empty(n: int) -> Grid:
    return [["." for _ in range(n)] for _ in range(n)]


def shelves(n: int, shelf_width: int = 2, shelf_length: int | None = None) -> Grid:
    """Тавиурын эгнээ. Гадна хүрээ (1 нүд) чөлөөтэй.
    shelf_width  — нэг тавиурын өргөн (багана); тавиур хооронд 1 нүдний гарц.
    shelf_length — тавиурын нэг хэсгийн урт (мөр); хэсэг хооронд 1 мөр хөндлөн гарц.
                   None бол n//2 − 1 (төвд нэг хөндлөн гарц)."""
    if n < 4:
        raise ValueError("n ≥ 4 байх ёстой")
    if shelf_width < 1:
        raise ValueError("shelf_width ≥ 1 байх ёстой")
    if shelf_length is None:
        shelf_length = n // 2 - 1
    if shelf_length < 1:
        raise ValueError("shelf_length ≥ 1 байх ёстой")
    g = _empty(n)
    for x in range(1, n - 1):
        if (x - 1) % (shelf_width + 1) == shelf_width:      # босоо гарц
            continue
        for y in range(1, n - 1):
            if (y - 1) % (shelf_length + 1) != shelf_length:  # хөндлөн гарц биш
                g[y][x] = "#"
    g[0][0] = "S"
    g[n - 1][n - 1] = "G"
    return g


def serpentine(n: int, corridor: int = 2) -> Grid:
    """Могой хэлбэр: `corridor` өргөнтэй коридор, босоо хананы нүх ээлжлэн доод/дээд.
    Эхлэл зүүн дээд, зорилго баруун дээд -> Манхэттэн зай бодит замаас хамаагүй богино."""
    if n < 4:
        raise ValueError("n ≥ 4 байх ёстой")
    if corridor < 1:
        raise ValueError("corridor ≥ 1 байх ёстой")
    g = _empty(n)
    for i, x in enumerate(range(corridor, n - 1, corridor + 1)):
        gap = n - 1 if i % 2 == 0 else 0
        for y in range(n):
            if y != gap:
                g[y][x] = "#"
    g[0][0] = "S"
    g[0][n - 1] = "G"
    return g


def random_map(n: int, density: float = 0.25, seed: int = 42,
               max_tries: int = 10_000) -> Grid:
    """Санамсаргүй саад. Зам байхгүй бол дахин үүсгэнэ (seed-ээс хамаарч тодорхой)."""
    if n < 2:
        raise ValueError("n ≥ 2 байх ёстой")
    if not 0.0 <= density < 1.0:
        raise ValueError("density нь [0, 1) хооронд байх ёстой")
    rng = random.Random(seed)
    for _ in range(max_tries):
        g = [["#" if rng.random() < density else "." for _ in range(n)] for _ in range(n)]
        g[0][0], g[n - 1][n - 1] = "S", "G"
        if bfs_len(g) is not None:
            return g
    raise RuntimeError(f"{max_tries} оролдлогоор зам бүхий зураглал олдсонгүй — density-г багасга")


def bfs_len(g) -> int | None:
    n_y, n_x = len(g), len(g[0])
    start = next((x, y) for y in range(n_y) for x in range(n_x) if g[y][x] == "S")
    goal = next((x, y) for y in range(n_y) for x in range(n_x) if g[y][x] == "G")
    dist = {start: 0}
    q = deque([start])
    while q:
        s = q.popleft()
        if s == goal:
            return dist[s]
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            x, y = s[0] + dx, s[1] + dy
            if 0 <= x < n_x and 0 <= y < n_y and g[y][x] != "#" and (x, y) not in dist:
                dist[(x, y)] = dist[s] + 1
                q.append((x, y))
    return None


def to_text(g) -> str:
    return "\n".join("".join(r) for r in g)
