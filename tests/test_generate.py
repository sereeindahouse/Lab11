"""Зураглал үүсгэгч (warehouse/generate.py) ба олон оролдлогын үнэлгээний тест."""
import pytest

from warehouse import generate
from warehouse.env import GridWorld
from warehouse.experiment import evaluate_map
from warehouse.maps import load


def env_of(grid, name="g"):
    return GridWorld(["".join(r) for r in grid], name)


@pytest.mark.parametrize("n", [10, 20])
def test_anhdagch_parametr_bolen_zuraglaltai_ijil(n):
    """Анхдагч параметр maps/ доторх файлыг яг давтана — өмнөх үр дүн хүчинтэй хэвээр."""
    assert env_of(generate.shelves(n)).grid == load(f"m{n}_a").grid
    assert env_of(generate.serpentine(n)).grid == load(f"m{n}_b").grid
    assert env_of(generate.random_map(n, 0.25, seed=42)).grid == load(f"m{n}_c").grid


@pytest.mark.parametrize("n,w,L", [(5, 1, 1), (12, 3, 2), (15, 4, 13), (25, 2, 5)])
def test_taviur_parametr_ba_zam(n, w, L):
    g = generate.shelves(n, shelf_width=w, shelf_length=L)
    assert len(g) == n and all(len(r) == n for r in g)
    assert generate.bfs_len(g) == 2 * (n - 1)          # хүрээ чөлөөтэй -> Манхэттэн зай
    # хамгийн эхний тавиур (x=1..w) нь y=1..L хүртэл үргэлжилнэ
    for x in range(1, min(w, n - 2) + 1):
        assert all(g[y][x] == "#" for y in range(1, min(L, n - 2) + 1))


@pytest.mark.parametrize("n,c", [(5, 1), (10, 3), (20, 4)])
def test_mogoi_zamtai(n, c):
    g = generate.serpentine(n, corridor=c)
    assert generate.bfs_len(g) is not None
    assert g[0][n - 1] == "G"


def test_sanamsargui_seed_tegsh_ba_zamtai():
    a = generate.random_map(15, 0.3, seed=7)
    assert a == generate.random_map(15, 0.3, seed=7)
    assert a != generate.random_map(15, 0.3, seed=8)
    assert generate.bfs_len(a) is not None


@pytest.mark.parametrize("call", [lambda: generate.shelves(3),
                                  lambda: generate.shelves(10, shelf_width=0),
                                  lambda: generate.serpentine(10, corridor=0),
                                  lambda: generate.random_map(10, density=1.0)])
def test_buruu_parametr(call):
    with pytest.raises(ValueError):
        call()


def test_evaluate_map_p1_astar_tai_taarna():
    s, rows = evaluate_map(load("m05_a"), p=0.8, episodes=20, seed=42)
    assert s["p1_match"] and s["astar_cost"] == 8
    assert len(rows) == 20 and all(r["steps"] >= 8 for r in rows if r["success"])
    # ижил seed -> ижил үр дүн
    assert evaluate_map(load("m05_a"), p=0.8, episodes=20, seed=42)[1] == rows


def test_evaluate_map_zamgui():
    s, rows = evaluate_map(load("no_path"), p=0.8, episodes=5, max_steps=30)
    assert s["success_rate"] == 0 and s["timeouts"] == 5 and not s["p1_match"]
