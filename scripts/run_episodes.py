"""XIV долоо хоногийн туршилт: 900 оролдлого ба p=1 харьцуулалт.

1) p = 1 харьцуулалт: VI-ийн policy-г дагасан замын урт A*-ийн хамгийн богино замтай тэнцүү эсэх.
2) p = 0.8: 9 зураглал × 100 оролдлого (нийт 900), seed 42, 200 алхмын хязгаар.
   Оролдлого i нь бүх зураглал дээр ижил санамсаргүй урсгал random.Random(seed + i) ашиглана.

Гаралт: results/episodes_p08.csv          — 900 мөр, оролдлого бүр
        results/episodes_summary.csv      — зураглал бүрийн дүгнэлт (багшид үзүүлэх хүснэгт)
        results/episodes_p08.png          — алхмын тархалт (A* доод хязгаартай) ба амжилтын хувь

    python scripts/run_episodes.py                    # анхдагч: 100 оролдлого, 200 алхам
    python scripts/run_episodes.py --max-steps 500    # m20_b-ийн хязгаарын нөлөөг шалгах
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from warehouse.experiment import evaluate_map  # noqa: E402
from warehouse.maps import load_all  # noqa: E402

OUT = ROOT / "results"


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--p", type=float, default=0.8)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=200)
    args = ap.parse_args(argv)

    OUT.mkdir(exist_ok=True)
    envs = load_all()
    summaries, episode_rows = [], []
    for env in envs:
        s, eps = evaluate_map(env, p=args.p, gamma=args.gamma, episodes=args.episodes,
                              seed=args.seed, max_steps=args.max_steps)
        summaries.append(s)
        episode_rows += eps
        print(f"{s['map']:6s} A*={s['astar_cost']:>4}  p=1 VI={s['vi_p1_steps']:>4} "
              f"({'таарсан' if s['p1_match'] else 'ЗӨРСӨН'})  |  p={args.p}: "
              f"амжилт {s['success_rate']:.0%}, дундаж алхам {s['mean_steps']}, "
              f"медиан {s['median_steps']}, хязгаарт хүрсэн {s['timeouts']}")

    suffix = "" if args.max_steps == 200 else f"_max{args.max_steps}"
    with open(OUT / f"episodes_p08{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(episode_rows[0]))
        w.writeheader()
        w.writerows(episode_rows)
    with open(OUT / f"episodes_summary{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0]))
        w.writeheader()
        w.writerows(summaries)

    from warehouse.experiment import plot_episodes
    fig = plot_episodes(summaries, episode_rows, args.max_steps, args.p)
    fig.savefig(OUT / f"episodes_p08{suffix}.png", dpi=130)

    total = len(episode_rows)
    ok = sum(r["success"] for r in episode_rows)
    print(f"\nНийт {total} оролдлого: {ok} амжилттай ({ok / total:.1%}). "
          f"p=1 харьцуулалт: {sum(s['p1_match'] for s in summaries)}/{len(summaries)} таарсан.")


if __name__ == "__main__":
    main()
