"""XIV долоо хоногийн туршилт: VI, A* (replan), A* (blind) харьцуулалт.

Гаралт: results/xiv_episodes.csv        — эпизод бүрийн мөр (9 × 100 × 3)
        results/xiv_summary.csv        — зураглал бүрийн хураангуй
        results/xiv_p1_compare.csv     — p=1 үеийн A* ба VI-ийн хугацаа
        results/xiv_vi_variants.csv    — VI-ийн хувилбарууд
        results/xiv_success.png        — амжилтын хувь (бүлэглэсэн багана)
        results/xiv_v_theory_vs_empirical.png — V(S) онол ба туршилт
        results/xiv_p1_time.png        — p=1 үеийн хугацаа (лог шкал)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402

from warehouse.experiment import compare_p1, run_xiv, summarize, vi_variants  # noqa: E402
from warehouse.maps import MAIN_MAPS  # noqa: E402

OUT = ROOT / "results"


def write_csv(path: Path, rows: list[dict]) -> None:
    """Dict жагсаалтыг utf-8 CSV-д бичнэ."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot_success(rows: list[dict], names: list[str]) -> None:
    """Зураглал бүрт 3 аргын амжилтын хувийг бүлэглэсэн баганаар зурна."""
    labels = {"vi": "VI", "astar_replan": "A* (replan)", "astar_blind": "A* (blind)"}
    fig, ax = plt.subplots(figsize=(12, 4.5))
    width = 0.27
    for k, method in enumerate(labels):
        pct = []
        for name in names:
            mr = [r for r in rows if r["map"] == name and r["method"] == method]
            pct.append(100 * sum(r["success"] for r in mr) / len(mr))
        xs = [i + (k - 1) * width for i in range(len(names))]
        ax.bar(xs, pct, width, label=labels[method])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel("амжилт, %")
    ax.set_ylim(0, 105)
    ax.set_title("Амжилтын хувь (p = 0.8): VI, A* (replan), A* (blind)")
    ax.legend()
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "xiv_success.png", dpi=130)
    plt.close(fig)


def plot_theory_vs_empirical(summary: list[dict]) -> None:
    """V(S) онолын утга ба туршилтын дундаж (алдааны зурвастай) — y = x шугамтай."""
    xs = [r["V_start_theory"] for r in summary]
    ys = [r["V_start_empirical"] for r in summary]
    es = [r["stderr_empirical"] for r in summary]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.errorbar(xs, ys, yerr=es, fmt="o", capsize=4, label="зураглал")
    for r, x, y in zip(summary, xs, ys):
        ax.annotate(r["map"], (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
    lo, hi = min(xs + ys) - 2, max(xs + ys) + 2
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="y = x")
    ax.set_xlabel("V(S) онол (VI)")
    ax.set_ylabel("туршилтын дундаж discounted return")
    ax.set_title("V(S): онол ба туршилт (алдаа = stderr)")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "xiv_v_theory_vs_empirical.png", dpi=130)
    plt.close(fig)


def plot_p1_time(p1: list[dict]) -> None:
    """p=1 үед A* ба VI-ийн хугацаа (мс), лог шкалтай бар диаграмм."""
    names = [r["map"] for r in p1]
    width = 0.4
    xs = range(len(names))
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar([x - width / 2 for x in xs], [r["astar_ms"] for r in p1], width, label="A* (ms)")
    ax.bar([x + width / 2 for x in xs], [r["vi_ms"] for r in p1], width, label="VI (ms)")
    ax.set_yscale("log")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(names)
    ax.set_ylabel("хугацаа, мс (лог)")
    ax.set_title("p = 1: A* болон Value Iteration-ий төлөвлөлтийн хугацаа")
    ax.legend()
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "xiv_p1_time.png", dpi=130)
    plt.close(fig)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)

    rows = run_xiv(MAIN_MAPS)
    write_csv(OUT / "xiv_episodes.csv", rows)

    summary = summarize(rows, MAIN_MAPS)
    write_csv(OUT / "xiv_summary.csv", summary)

    p1 = compare_p1(MAIN_MAPS)
    write_csv(OUT / "xiv_p1_compare.csv", p1)

    variants = vi_variants(MAIN_MAPS)
    write_csv(OUT / "xiv_vi_variants.csv", variants)

    plot_success(rows, MAIN_MAPS)
    plot_theory_vs_empirical(summary)
    plot_p1_time(p1)

    for r in summary:
        print(r)
    print("--- p=1 ---")
    for r in p1:
        print(r)
    print("--- vi variants ---")
    for r in variants:
        print(r)


if __name__ == "__main__":
    main()
