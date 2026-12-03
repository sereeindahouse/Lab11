"""XIV долоо хоногийн тест: сохор/replan гүйцэтгэл, туршилтын давтагдах чанар (Сэргэлэн).

Бүх тест хурдан ажиллана (нийт < 20 секунд).
"""
import random

from warehouse.astar import astar
from warehouse.env import GridWorld
from warehouse.experiment import (action_towards, run_astar_blind, run_astar_replan,
                                  run_xiv, summarize)
from warehouse.maps import load


def test_blind_p1_exact_L_star_on_m10_b():
    """p=1 үед сохор гүйцэтгэл яг L* алхамаар зорилгод хүрнэ."""
    env = load("m10_b")
    L = astar(env).cost
    res = run_astar_blind(env, 1.0, random.Random(0))
    assert res["success"]
    assert res["steps"] == L


def test_replan_p1_exact_L_star_no_replans():
    """p=1 үед replan нь яг L* алхамаар, нэг ч дахин төлөвлөлтгүйгээр хүрнэ."""
    env = load("m10_b")
    L = astar(env).cost
    res = run_astar_replan(env, 1.0, random.Random(0))
    assert res["success"]
    assert res["steps"] == L
    assert res["replans"] == 0


def test_action_towards_all_four_directions():
    """Хөрш нүд бүрт зөв үйлдлийн тэмдэгт буцна."""
    c = (2, 2)
    assert action_towards(c, (2, 1)) == "U"
    assert action_towards(c, (2, 3)) == "D"
    assert action_towards(c, (1, 2)) == "L"
    assert action_towards(c, (3, 2)) == "R"


def test_run_xiv_is_reproducible():
    """Ижил seed-ээр хоёр удаа ажиллуулахад мөр бүр яг ижил байна."""
    first = run_xiv(["m05_a"], episodes=10)
    second = run_xiv(["m05_a"], episodes=10)
    assert first == second


def test_run_xiv_row_count_and_keys():
    """Мөрийн тоо = зураглал × эпизод × 3, мөр бүр шаардлагатай түлхүүртэй.
    Амжилтгүй мөрийг хасахгүй."""
    names = ["m05_a", "m05_b"]
    rows = run_xiv(names, episodes=5)
    assert len(rows) == len(names) * 5 * 3
    expected = {"map", "method", "episode", "seed", "success", "steps",
                "return", "discounted_return", "replans"}
    assert all(set(r) == expected for r in rows)


def test_vi_always_succeeds_and_blind_is_worse_on_m05_a():
    """m05_a дээр VI 50 эпизодийн бүгдэд амжилттай, сохор гүйцэтгэл бага амжилттай."""
    rows = run_xiv(["m05_a"], episodes=50)
    vi = [r for r in rows if r["method"] == "vi"]
    blind = [r for r in rows if r["method"] == "astar_blind"]
    assert all(r["success"] for r in vi)
    assert sum(r["success"] for r in blind) < len(vi)


def test_summarize_abs_gap_within_stderr_on_m05_a():
    """300 эпизодийн туршилтын дундаж V(S)-ийн онолтой зөрүү статистик алдаанд багтана."""
    rows = run_xiv(["m05_a"], episodes=300)
    row = summarize(rows, ["m05_a"])[0]
    assert row["abs_gap"] < 4 * row["stderr_empirical"] + 0.05


def test_start_is_goal_gives_zero_step_success():
    """Эхлэл = зорилго бол replan ба blind хоёулаа 0 алхамтай амжилт буцаана."""
    env = GridWorld.from_string("SG")
    env.start = env.goal
    for fn in (run_astar_replan, run_astar_blind):
        res = fn(env, 0.8, random.Random(0))
        assert res["success"]
        assert res["steps"] == 0
