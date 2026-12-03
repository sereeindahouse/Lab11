"""Зураглал, зам, policy, утгын (V) зургийг matplotlib-ээр зурах (XII долоо хоног · хамт)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

from .env import ARROW, GridWorld, State


def draw(env: GridWorld, ax=None, path: list[State] | None = None,
         policy: dict[State, str] | None = None, values: dict[State, float] | None = None,
         expanded: list[State] | None = None, robot: State | None = None,
         trail: list[State] | None = None, title: str | None = None,
         coords: bool = False):
    """Зураглал, зам, policy, утгын зургийг ax дээр зурна (ax байхгүй бол шинээр үүсгэнэ).
    coords=True үед тэнхлэг дээр баганын (x) ба мөрийн (y) дугаарыг харуулна."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    H, W = env.height, env.width

    # Нүд бүрийг вектор тэгш өнцөгтөөр зурна (imshow шиг растер биш) — томруулахад бүдгэрэхгүй.
    cmap = plt.get_cmap("YlGn")
    if values:
        vlo, vhi = min(values.values()), max(values.values())
        span = (vhi - vlo) or 1.0
    cells, colors, edges = [], [], []
    for y in range(H):
        for x in range(W):
            if env.grid[y][x] == "#":
                color = edge = "#5b4636"
            elif values and (x, y) in values:
                color, edge = cmap(0.08 + 0.85 * (values[(x, y)] - vlo) / span), "#ffffff"
            else:
                color, edge = "#f7f5ef", "#dcdfe4"
            cells.append(Rectangle((x - .5, y - .5), 1, 1))
            colors.append(color)
            edges.append(edge)
    ax.add_collection(PatchCollection(cells, facecolors=colors, edgecolors=edges,
                                      linewidths=.6, zorder=0))
    ax.set_xlim(-.5, W - .5)
    ax.set_ylim(H - .5, -.5)
    ax.set_aspect("equal")

    if expanded:
        xs, ys = zip(*expanded)
        ax.scatter(xs, ys, s=(220 / W) ** 2, marker="s", color="#9ecae1", alpha=.55, lw=0)
    if path:
        xs, ys = zip(*path)
        ax.plot(xs, ys, color="#d7301f", lw=max(1.2, 6 - W / 5), solid_capstyle="round")
    if trail:
        xs, ys = zip(*trail)
        ax.plot(xs, ys, color="#6a51a3", lw=1.5, alpha=.8)
    if policy:
        fs = max(5, 16 - W * 0.55)
        lo = min(values.values()) if values else 0
        hi = max(values.values()) if values else 1
        for (x, y), a in policy.items():
            if (x, y) != env.goal:
                dark = values and hi > lo and (values[(x, y)] - lo) / (hi - lo) > 0.6
                ax.text(x, y, ARROW[a], ha="center", va="center", fontsize=fs,
                        color="white" if dark else "#08306b")
    if values and W <= 10:
        lo, hi = min(values.values()), max(values.values())
        for (x, y), v in values.items():
            dark = hi > lo and (v - lo) / (hi - lo) > 0.6
            ax.text(x, y + 0.32, f"{v:.1f}", ha="center", va="center", fontsize=6,
                    color="white" if dark else "#333")

    sx, sy = env.start
    gx, gy = env.goal
    ax.text(sx, sy, "S", ha="center", va="center", fontsize=max(7, 15 - W / 2), weight="bold",
            color="white", bbox=dict(boxstyle="round,pad=.2", fc="#2171b5", ec="none"))
    ax.text(gx, gy, "G", ha="center", va="center", fontsize=max(7, 15 - W / 2), weight="bold",
            color="white", bbox=dict(boxstyle="round,pad=.2", fc="#238b45", ec="none"))
    if robot:
        ax.plot(*robot, marker="o", ms=max(5, 18 - W / 2), color="#ff7f00", mec="black")

    for spine in ax.spines.values():
        spine.set_color("#cfd4dc")
    if coords:
        ax.set_xticks(range(W))
        ax.set_yticks(range(H))
        ax.tick_params(which="major", length=0, labelsize=max(5, 10 - W / 5),
                       labeltop=True, labelbottom=False)
        ax.tick_params(which="minor", length=0)
    else:
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    if title:
        ax.set_title(title, fontsize=10)
    return ax
