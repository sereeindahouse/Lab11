"""XIV долоо хоног (11.20–11.26) · Хариуцагч: Сэргэлэн

Туршилт: Value Iteration, A* (замаа дахин төлөвлөдөг) ба A* (сохор гүйцэтгэл)
гурван аргыг ижил санамсаргүй дараалалтай эпизодууд дээр харьцуулна.
Онолын V(S)-ийг туршилтын дундаж discounted return-тэй тулгана.
"""
from __future__ import annotations

import math
import random
import statistics
import time

from .astar import astar
from .env import DELTA, GridWorld, State
from .maps import MAIN_MAPS, load
from .vi import run_episode, value_iteration

METHODS = ("vi", "astar_replan", "astar_blind")


def action_towards(a_cell: State, b_cell: State) -> str:
    """a нүднээс хөрш b нүд рүү хүргэх үйлдлийн тэмдэгтийг (U/D/L/R) буцаана."""
    delta = (b_cell[0] - a_cell[0], b_cell[1] - a_cell[1])
    for action, d in DELTA.items():
        if d == delta:
            return action
    raise ValueError(f"{a_cell} ба {b_cell} хөрш нүд биш")


def _episode_result(success: bool, steps: int, total: float, disc: float,
                    trail: list[State], choose_ns: int, replans: int) -> dict:
    """Эпизодын үр дүнг run_episode-ийн түлхүүрүүдтэй адил dict болгоно."""
    return {"success": success, "steps": steps, "return": total,
            "discounted_return": disc, "trail": trail,
            "choose_us_per_step": (choose_ns / steps / 1000) if steps else 0.0,
            "replans": replans}


def run_astar_replan(env: GridWorld, p: float, rng: random.Random,
                     max_steps: int = 200, gamma: float = 0.95) -> dict:
    """A* замаар явж, гулсаж хазайсан бүр дээр замаа дахин төлөвлөнө.
    Дахин төлөвлөх хугацааг choose_us_per_step-д оруулна."""
    s = env.start
    if env.is_terminal(s):
        return _episode_result(True, 0, 0.0, 0.0, [s], 0, 0)
    path = astar(env, start=s).path
    total, disc, trail = 0.0, 0.0, [s]
    steps, replans, choose_ns = 0, 0, 0
    success = False
    while steps < max_steps and path is not None and len(path) >= 2:
        nxt = path[1]
        a = action_towards(s, nxt)
        s2 = env.sample_step(s, a, p, rng)
        steps += 1
        r = env.reward(s, a, s2)
        total += r
        disc += gamma ** (steps - 1) * r
        trail.append(s2)
        if s2 == nxt:
            path = path[1:]
        else:
            t = time.perf_counter_ns()
            path = astar(env, start=s2).path
            choose_ns += time.perf_counter_ns() - t
            replans += 1
        s = s2
        if env.is_terminal(s):
            success = True
            break
    return _episode_result(success, steps, total, disc, trail, choose_ns, replans)


def run_astar_blind(env: GridWorld, p: float, rng: random.Random,
                    max_steps: int = 200, gamma: float = 0.95) -> dict:
    """Эхний A* замын үйлдлүүдийг гулсалтаас үл хамааран дарааллаар нь гүйцэтгэнэ.
    Үйлдлийн жагсаалт хоосроход эсвэл max_steps-д хүрвэл зогсоно."""
    s = env.start
    if env.is_terminal(s):
        return _episode_result(True, 0, 0.0, 0.0, [s], 0, 0)
    path = astar(env, start=s).path or []
    actions = [action_towards(a, b) for a, b in zip(path, path[1:])]
    total, disc, trail = 0.0, 0.0, [s]
    steps = 0
    success = False
    for a in actions[:max_steps]:
        s2 = env.sample_step(s, a, p, rng)
        steps += 1
        r = env.reward(s, a, s2)
        total += r
        disc += gamma ** (steps - 1) * r
        trail.append(s2)
        s = s2
        if env.is_terminal(s):
            success = True
            break
    return _episode_result(success, steps, total, disc, trail, 0, 0)


def episode_seed(seed: int, map_index: int, episode: int) -> int:
    """Нэг эпизодын санамсаргүй үр (seed): ижил эпизод бүрт ижил дараалал өгнө."""
    return seed * 1_000_000 + map_index * 1000 + episode


def run_xiv(names: list[str] = MAIN_MAPS, episodes: int = 100, seed: int = 42,
            p: float = 0.8, max_steps: int = 200, gamma: float = 0.95) -> list[dict]:
    """Зураглал бүр дээр VI-г нэг удаа бодож, эпизод бүрт гурван аргыг
    тус бүр өөрийн random.Random(seed)-ээр ажиллуулна. Бүх мөрийг (амжилтгүйг ч) буцаана."""
    rows: list[dict] = []
    for map_index, name in enumerate(names):
        env = load(name)
        vi = value_iteration(env, p=p, gamma=gamma)
        for episode in range(episodes):
            s_seed = episode_seed(seed, map_index, episode)
            for method in METHODS:
                rng = random.Random(s_seed)
                if method == "vi":
                    res = run_episode(env, vi.policy, p, rng, max_steps, gamma)
                elif method == "astar_replan":
                    res = run_astar_replan(env, p, rng, max_steps, gamma)
                else:
                    res = run_astar_blind(env, p, rng, max_steps, gamma)
                rows.append({"map": name, "method": method, "episode": episode,
                             "seed": s_seed, "success": res["success"],
                             "steps": res["steps"], "return": res["return"],
                             "discounted_return": res["discounted_return"],
                             "replans": res.get("replans", 0)})
    return rows


def summarize(rows: list[dict], names: list[str] = MAIN_MAPS,
              p: float = 0.8, gamma: float = 0.95) -> list[dict]:
    """Зураглал бүрээр нэг мөр: амжилтын тоо, алхмын дундаж, V(S) онол ба туршилт.
    mean_steps сул эпизодыг (амжилттай) дундажилна; max_steps_vi нь амжилттай VI эпизодын хамгийн их алхам."""
    out: list[dict] = []
    for name in names:
        env = load(name)
        mrows = [r for r in rows if r["map"] == name]
        by = {m: [r for r in mrows if r["method"] == m] for m in METHODS}
        vi_rows = by["vi"]
        ok = {m: [r for r in by[m] if r["success"]] for m in METHODS}
        disc = [r["discounted_return"] for r in vi_rows]
        n = len(disc)
        mean_disc = statistics.mean(disc)
        sd = statistics.stdev(disc) if n > 1 else 0.0
        stderr = sd / math.sqrt(n) if n else 0.0
        v_theory = value_iteration(env, p=p, gamma=gamma).V[env.start]
        out.append({
            "map": name,
            "L_star": astar(env).cost,
            "success_vi": len(ok["vi"]),
            "success_replan": len(ok["astar_replan"]),
            "success_blind": len(ok["astar_blind"]),
            "mean_steps_vi": round(statistics.mean(r["steps"] for r in ok["vi"]), 2)
            if ok["vi"] else None,
            "mean_steps_replan": round(statistics.mean(r["steps"] for r in ok["astar_replan"]), 2)
            if ok["astar_replan"] else None,
            "max_steps_vi": max((r["steps"] for r in ok["vi"]), default=None),
            "V_start_theory": round(v_theory, 3),
            "V_start_empirical": round(mean_disc, 3),
            "stderr_empirical": round(stderr, 3),
            "abs_gap": round(abs(v_theory - mean_disc), 3),
        })
    return out


def compare_p1(names: list[str] = MAIN_MAPS, astar_repeat: int = 20,
               vi_repeat: int = 5) -> list[dict]:
    """p=1 үед A* ба VI-ийн хугацаа, өргөтгөсөн оройн тоо, алхмын тоог харьцуулна."""
    out: list[dict] = []
    for name in names:
        env = load(name)
        first = astar(env)
        astar_ms = statistics.median(astar(env).time_ms for _ in range(astar_repeat))
        vi = value_iteration(env, p=1.0)
        vi_ms = statistics.median(value_iteration(env, p=1.0).plan_ms
                                  for _ in range(vi_repeat))
        ep = run_episode(env, vi.policy, 1.0, random.Random(0), max_steps=1000)
        out.append({
            "map": name,
            "astar_cost": first.cost,
            "vi_path_len": ep["steps"],
            "astar_expanded": first.expanded,
            "vi_updates": vi.updates,
            "astar_ms": round(astar_ms, 4),
            "vi_ms": round(vi_ms, 2),
            "speedup": round(vi_ms / astar_ms, 1) if astar_ms > 0 else None,
        })
    return out


def vi_variants(names: list[str] = MAIN_MAPS, p: float = 0.8) -> list[dict]:
    """VI-ийн хувилбарууд (Гаусс-Зейдель, gamma=0.99, хаалттай нүд хасах) давталтад хэрхэн нөлөөлөхийг харьцуулна."""
    out: list[dict] = []
    for name in names:
        env = load(name)
        sync = value_iteration(env, p=p, gamma=0.95)
        inplace = value_iteration(env, p=p, gamma=0.95, in_place=True)
        g99 = value_iteration(env, p=p, gamma=0.99)
        pruned = value_iteration(env, p=p, gamma=0.95, prune_unreachable=True)
        changed = sum(1 for s, a in sync.policy.items() if g99.policy.get(s) != a)
        out.append({
            "map": name,
            "iters_sync": sync.iterations,
            "iters_inplace": inplace.iterations,
            "saving_pct": round(100 * (1 - inplace.iterations / sync.iterations), 1),
            "iters_gamma099": g99.iterations,
            "policy_changed_cells": changed,
            "iters_pruned": pruned.iterations,
        })
    return out
