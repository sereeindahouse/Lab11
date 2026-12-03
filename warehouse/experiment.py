"""XIV долоо хоног: олон оролдлогын үнэлгээ (scripts/run_episodes.py ба Streamlit демо хуваалцана).

Зураглал бүрт:
  * A* хамгийн богино зам (p=1 үеийн доод хязгаар)
  * p=1 үед VI policy-г дагасан алхмын тоо — A*-тай тэнцүү байх ёстой
  * p (анхдагч 0.8) үед N оролдлого: амжилт, алхам, нийт шагнал
"""
from __future__ import annotations

import random
import statistics

from .astar import astar
from .env import GridWorld
from .vi import run_episode, value_iteration


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def evaluate_map(env: GridWorld, p: float = 0.8, gamma: float = 0.95, episodes: int = 100,
                 seed: int = 42, max_steps: int = 200) -> tuple[dict, list[dict]]:
    a = astar(env)
    vi1 = value_iteration(env, p=1.0, gamma=gamma)
    det = run_episode(env, vi1.policy, 1.0, random.Random(seed), max_steps=max_steps)
    vi_p1_steps = det["steps"] if det["success"] else None

    r = value_iteration(env, p=p, gamma=gamma)
    rows = []
    for i in range(episodes):
        ep = run_episode(env, r.policy, p, random.Random(seed + i), max_steps=max_steps)
        rows.append({"map": env.name, "p": p, "episode": i, "seed": seed + i,
                     "success": ep["success"], "steps": ep["steps"],
                     "return": round(ep["return"], 2),
                     "extra_steps_vs_astar": (ep["steps"] - a.cost)
                     if ep["success"] and a.cost is not None else None})

    succ = [x for x in rows if x["success"]]
    steps = [x["steps"] for x in succ]
    returns = [x["return"] for x in rows]
    summary = {
        "map": env.name,
        "size": f"{env.width}x{env.height}",
        "astar_cost": a.cost,
        "vi_p1_steps": vi_p1_steps,
        "p1_match": a.cost is not None and vi_p1_steps == a.cost,
        "p": p,
        "episodes": episodes,
        "max_steps": max_steps,
        "success_rate": round(len(succ) / episodes, 3),
        "timeouts": episodes - len(succ),
        "mean_steps": round(statistics.mean(steps), 1) if steps else None,
        "median_steps": statistics.median(steps) if steps else None,
        "p90_steps": round(_pct(steps, 0.9), 1) if steps else None,
        "max_steps_seen": max(steps) if steps else None,
        "steps_over_astar": round(statistics.mean(steps) / a.cost, 2)
        if steps and a.cost else None,
        "mean_return": round(statistics.mean(returns), 2),
        "std_return": round(statistics.pstdev(returns), 2),
        "vi_iterations": r.iterations,
        "V_start": round(r.V[env.start], 3),
    }
    return summary, rows


def plot_episodes(summaries: list[dict], rows: list[dict], max_steps: int, p: float):
    """Зүүн: зураглал бүрийн амжилттай оролдлогын алхмын тархалт (хайрцаг) + A* (улаан ромб).
    Баруун: дундаж алхам / A* — гулсалт замыг хэд дахин уртасгасан бэ.
    Зураглалын нэрийн доор амжилтын хувь."""
    import matplotlib.pyplot as plt

    names = [s["map"] for s in summaries]
    labels = [f"{s['map']}\n{s['success_rate']:.0%}" for s in summaries]
    data = [[r["steps"] for r in rows if r["map"] == n and r["success"]] or [0] for n in names]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [3, 1.2]})
    ax1.boxplot(data, showfliers=True)
    ax1.set_xticks(range(1, len(names) + 1), labels)   # matplotlib < 3.9-д ч ажиллана
    ax1.scatter(range(1, len(names) + 1), [s["astar_cost"] or 0 for s in summaries],
                marker="D", color="#d7301f", zorder=3, label="A* хамгийн богино (p=1)")
    ax1.axhline(max_steps, color="gray", ls="--", lw=1, label=f"алхмын хязгаар {max_steps}")
    ax1.set_ylabel("алхам (амжилттай оролдлого)")
    ax1.set_xlabel("зураглал / амжилтын хувь")
    ax1.set_title(f"p = {p}: {len(rows)} оролдлогын алхмын тархалт")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(alpha=.3, axis="y")

    ratio = [s["steps_over_astar"] or 0 for s in summaries]
    bars = ax2.barh(names[::-1], ratio[::-1], color="#2c7fb8")
    for b, v in zip(bars, ratio[::-1]):
        ax2.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.2f}×",
                 ha="left", va="center", fontsize=8)
    ax2.axvline(1, color="#d7301f", lw=1)
    ax2.set_xlim(0, max(ratio + [1]) * 1.2)
    ax2.set_title("Дундаж алхам / A*")
    fig.tight_layout()
    return fig
