"""Вэб (Vercel) хувилбарт зориулсан JSON API-ийн логик.

Зөвхөн стандарт сан ашиглана (numpy/matplotlib шаардлагагүй) — serverless функцэд хөнгөн.
Зургийг хөтөч дээр SVG-ээр зурна; энд зөвхөн тоо, зам, policy-г буцаана.

Query параметрүүд:
  source=builtin|gen        зураглалын эх үүсвэр (анхдагч builtin)
  map=m05_a ...             builtin үед (ALL_MAPS)
  kind=a|b|c, n=5..30       gen үед; a: width, length; b: corridor; c: density, mapseed
  goal=x,y                  зорилгын нүдийг зөөнө (саад, S, хүрээнээс гадуур биш)
  p, gamma, seed            VI/эпизодын параметр
  scope=this|all, episodes=10..500, max_steps=50..1000   (/api/episodes)
"""
from __future__ import annotations

import random
from functools import lru_cache

from .astar import astar, bfs
from .env import GridWorld
from .experiment import evaluate_map
from .generate import random_map, serpentine, shelves
from .maps import MAIN_MAPS, load
from .vi import run_episode, value_iteration

ALL_MAPS = ["m05_a", "m05_b", "m05_c",
            "m10_a", "m10_b", "m10_c",
            "m15_a", "m15_b", "m15_c",
            "m20_a", "m20_b", "m20_c",
            "m25_a", "m25_b", "m25_c",
            "m30_a", "m30_b", "m30_c",
            "no_path"]
P_OPTIONS = (1.0, 0.9, 0.8, 0.7)


class BadRequest(ValueError):
    pass


def _int(q: dict[str, str], key: str, default: int, lo: int, hi: int) -> int:
    """Query-ийн утгыг бүхэл тоо болгож, [lo, hi] хүрээг шалгана."""
    try:
        v = int(q.get(key, default))
    except (TypeError, ValueError) as e:
        raise BadRequest(f"{key} бүхэл тоо байх ёстой") from e
    if not lo <= v <= hi:
        raise BadRequest(f"{key} нь {lo}–{hi} хооронд байх ёстой")
    return v


def _gen_env(q: dict[str, str]) -> GridWorld:
    """source=gen үед санамсаргүй/параметрт зураглал үүсгэнэ."""
    kind = q.get("kind", "a")
    if kind not in ("a", "b", "c"):
        raise BadRequest('kind нь "a", "b", "c"-ийн нэг байх ёстой')
    n = _int(q, "n", 10, 5, 30)
    if kind == "a":
        width = _int(q, "width", 2, 1, 4)
        length = _int(q, "length", n // 2 - 1, 1, n - 2)
        grid = shelves(n, shelf_width=width, shelf_length=length)
        name = f"gen_a_n{n}_w{width}_l{length}"
    elif kind == "b":
        corridor = _int(q, "corridor", 2, 1, 4)
        grid = serpentine(n, corridor)
        name = f"gen_b_n{n}_c{corridor}"
    else:
        try:
            density = round(float(q.get("density", 0.25)), 2)
        except ValueError as e:
            raise BadRequest("density тоо байх ёстой") from e
        if not 0.0 <= density <= 0.40:
            raise BadRequest("density нь 0.00–0.40 хооронд байх ёстой")
        mapseed = _int(q, "mapseed", 42, 0, 999_999)
        try:
            grid = random_map(n, density, mapseed)
        except RuntimeError as e:
            raise BadRequest("энэ density/mapseed-ээр зам бүхий зураглал олдсонгүй") from e
        name = f"gen_c_n{n}_d{density:.2f}_s{mapseed}"
    return GridWorld(["".join(r) for r in grid], name=name)


def _move_goal(env: GridWorld, text: str) -> GridWorld:
    """goal="x,y" байвал G-г тэр нүдэнд зөөнө. Саад, S, хүрээнээс гадуур байж болохгүй."""
    try:
        x_s, y_s = text.split(",")
        x, y = int(x_s), int(y_s)
    except ValueError as e:
        raise BadRequest('goal нь "x,y" хэлбэрийн бүхэл тоо байх ёстой') from e
    if not env.in_bounds((x, y)):
        raise BadRequest("goal зураглалын хүрээнээс гадуур байна")
    if env.grid[y][x] in ("#", "S"):
        raise BadRequest("goal нь саад эсвэл эхлэх нүд дээр байж болохгүй")
    if (x, y) == env.goal:
        return env
    rows = [row.replace("G", ".") for row in env.grid]
    cells = list(rows[y])
    cells[x] = "G"
    rows[y] = "".join(cells)
    return GridWorld(rows, name=f"{env.name}_G{x},{y}")


def build_env(q: dict[str, str]) -> GridWorld:
    """Query-ээс зураглалын GridWorld-ийг бүтээнэ (builtin эсвэл gen, заавал goal)."""
    source = q.get("source", "builtin")
    if source == "builtin":
        name = q.get("map", "m05_a")
        if name not in ALL_MAPS:
            raise BadRequest(f"map нь {ALL_MAPS}-ийн нэг байх ёстой")
        env = load(name)
    elif source == "gen":
        env = _gen_env(q)
    else:
        raise BadRequest('source нь "builtin" эсвэл "gen" байх ёстой')
    if "goal" in q:
        env = _move_goal(env, q["goal"])
    return env


def _pgs(q: dict[str, str]) -> tuple[float, float, int]:
    """p, gamma, seed-ийг шалгаж буцаана."""
    try:
        p = round(float(q.get("p", 0.8)), 2)
        gamma = round(float(q.get("gamma", 0.95)), 2)
        seed = int(q.get("seed", 42))
    except ValueError as e:
        raise BadRequest("p, gamma, seed тоо байх ёстой") from e
    if p not in P_OPTIONS:
        raise BadRequest(f"p нь {P_OPTIONS}-ийн нэг байх ёстой")
    if not 0.80 <= gamma <= 0.99:
        raise BadRequest("gamma нь 0.80–0.99 хооронд байх ёстой")
    if not 0 <= seed <= 1_000_000:
        raise BadRequest("seed нь 0–1000000 хооронд байх ёстой")
    return p, gamma, seed


def parse_params(q: dict[str, str]) -> tuple[GridWorld, float, float, int]:
    """Query string-ийг шалгаж (env, p, gamma, seed) буцаана."""
    env = build_env(q)
    p, gamma, seed = _pgs(q)
    return env, p, gamma, seed


@lru_cache(maxsize=64)
def _plan(grid: tuple[str, ...], name: str, p: float, gamma: float):
    """Зураглал, A*, BFS, Value Iteration-ийг нэг удаа тооцоолж кэшлэнэ."""
    env = GridWorld(list(grid), name=name)
    return env, astar(env), bfs(env), value_iteration(env, p=p, gamma=gamma)


def solve(env: GridWorld, p: float, gamma: float, seed: int) -> dict:
    """Шалгагдсан параметрээр үр дүнг вэбт зориулсан JSON-д тохирох dict болгон буцаана."""
    env, a, b, r = _plan(tuple(env.grid), env.name, p, gamma)
    if a.path is None:
        # G хүрэх боломжгүй: 200 алхмын дэмий оролдлого явуулахгүй
        ep = {"success": False, "steps": 0, "return": 0.0, "trail": [env.start]}
    else:
        # Урт замтай (25/30) зураглалд 200 алхам хүрэлцэхгүй: A*-ийн уртын 3 дахин, хамгийн багадаа 200
        max_steps = max(200, 3 * int(a.cost))
        ep = run_episode(env, r.policy, p, random.Random(seed), max_steps=max_steps)
    return {
        "map": {"name": env.name, "width": env.width, "height": env.height,
                "grid": env.grid, "text": "\n".join(env.grid),
                "start": env.start, "goal": env.goal,
                "free_cells": len(env.states())},
        "astar": {"path": a.path, "cost": a.cost, "expanded": a.expanded,
                  "expanded_order": a.expanded_order, "time_ms": a.time_ms},
        "bfs": {"cost": b.cost, "expanded": b.expanded, "time_ms": b.time_ms},
        "vi": {"p": p, "gamma": gamma, "iterations": r.iterations, "converged": r.converged,
               "plan_ms": r.plan_ms, "V_start": r.V[env.start], "deltas": r.deltas,
               "V": [[x, y, v] for (x, y), v in r.V.items()],
               "policy": [[x, y, act] for (x, y), act in r.policy.items()]},
        "episode": {"seed": seed, "success": ep["success"], "steps": ep["steps"],
                    "return": ep["return"], "trail": ep["trail"],
                    "skipped": a.path is None,
                    "max_steps": 0 if a.path is None else max(200, 3 * int(a.cost))},
    }


def parse_episodes(q: dict[str, str]) -> tuple[str, GridWorld, float, float, int, int, int]:
    """/api/episodes-ийн параметрийг шалгана.
    Буцаах: (scope, env, p, gamma, seed, episodes, max_steps). scope="all" үед env-ийг алгасна."""
    scope = q.get("scope", "this")
    if scope not in ("this", "all"):
        raise BadRequest('scope нь "this" эсвэл "all" байх ёстой')
    env = build_env(q)
    p, gamma, seed = _pgs(q)
    n_episodes = _int(q, "episodes", 100, 10, 500)
    max_steps = _int(q, "max_steps", 200, 50, 1000)
    return scope, env, p, gamma, seed, n_episodes, max_steps


def _trim(rows: list[dict]) -> list[dict]:
    """Оролдлого бүрээс JSON-д хэрэгтэй гурван талбарыг л үлдээнэ."""
    return [{"map": r["map"], "success": r["success"], "steps": r["steps"]} for r in rows]


@lru_cache(maxsize=32)
def _episodes_this(grid: tuple[str, ...], name: str, p: float, gamma: float, seed: int,
                   n_episodes: int, max_steps: int) -> dict:
    env = GridWorld(list(grid), name=name)
    summary, rows = evaluate_map(env, p, gamma, n_episodes, seed, max_steps)
    return {"scope": "this", "summaries": [summary], "rows": _trim(rows)}


@lru_cache(maxsize=32)
def _episodes_all(p: float, gamma: float, seed: int, n_episodes: int, max_steps: int) -> dict:
    summaries, rows = [], []
    for name in MAIN_MAPS:
        summary, ep_rows = evaluate_map(load(name), p, gamma, n_episodes, seed, max_steps)
        summaries.append(summary)
        rows.extend(_trim(ep_rows))
    return {"scope": "all", "summaries": summaries, "rows": rows}


def episodes(scope: str, env: GridWorld, p: float, gamma: float, seed: int,
             n_episodes: int, max_steps: int) -> dict:
    """Олон оролдлогын статистик. scope="this": нэг зураглал; scope="all": MAIN_MAPS бүгд."""
    if scope == "all":
        return _episodes_all(p, gamma, seed, n_episodes, max_steps)
    return _episodes_this(tuple(env.grid), env.name, p, gamma, seed, n_episodes, max_steps)
