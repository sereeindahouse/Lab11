"""Вэб API-ийн (warehouse/web.py) тест."""
import json

import pytest

from warehouse.maps import MAIN_MAPS
from warehouse.web import (ALL_MAPS, BadRequest, build_env, episodes, parse_episodes,
                           parse_params, solve)

# Шинэ томоохон зураглалаас зөвхөн гурвыг (VI удаан тул) тестэнд оруулна
SOLVE_MAPS = ["m05_a", "m05_b", "m05_c", "m10_a", "m10_b", "m10_c",
              "m20_a", "m20_b", "m20_c", "no_path", "m15_a", "m25_b", "m30_c"]


@pytest.mark.parametrize("name", SOLVE_MAPS)
def test_solve_json_bolno(name):
    out = solve(*parse_params({"map": name, "p": "0.8", "gamma": "0.95", "seed": "42"}))
    json.dumps(out)                                   # JSON болгож чадах ёстой
    m = out["map"]
    assert len(out["vi"]["V"]) == m["free_cells"]
    assert out["episode"]["trail"][0] == m["start"]
    assert m["text"] == "\n".join(m["grid"])
    if name == "no_path":
        assert out["astar"]["path"] is None and not out["episode"]["success"]
    else:
        assert out["astar"]["cost"] == out["bfs"]["cost"]


def test_all_maps_contract():
    assert len(ALL_MAPS) == 19 and ALL_MAPS[-1] == "no_path"
    assert set(MAIN_MAPS) <= set(ALL_MAPS)


@pytest.mark.parametrize("q", [{"map": "nope"}, {"p": "0.5"}, {"gamma": "2"},
                               {"seed": "abc"}, {"seed": "-1"}, {"source": "x"}])
def test_buruu_oroltyg_tatgalzana(q):
    with pytest.raises(BadRequest):
        parse_params(q)


@pytest.mark.parametrize("q", [{"p": "abc"}, {"gamma": "0.79"}, {"gamma": "1.0"},
                               {"seed": "1000001"}, {"p": "1.5"}])
def test_hil_davsan_oroltyg_tatgalzana(q):
    with pytest.raises(BadRequest):
        parse_params(q)


@pytest.mark.parametrize("q, expected", [
    ({}, ("m05_a", 0.8, 0.95, 42)),
    ({"gamma": "0.80", "seed": "0"}, ("m05_a", 0.8, 0.8, 0)),
    ({"map": "m20_c", "p": "1", "gamma": "0.99", "seed": "1000000"}, ("m20_c", 1.0, 0.99, 1_000_000)),
    ({"map": "m30_a"}, ("m30_a", 0.8, 0.95, 42)),
])
def test_hil_utga_ba_default(q, expected):
    env, p, gamma, seed = parse_params(q)
    assert (env.name, p, gamma, seed) == expected


@pytest.mark.parametrize("q", [
    {"source": "gen", "kind": "a"},
    {"source": "gen", "kind": "a", "n": "20", "width": "3", "length": "4"},
    {"source": "gen", "kind": "b", "n": "12", "corridor": "1"},
    {"source": "gen", "kind": "c", "n": "15", "density": "0.2", "mapseed": "7"},
])
def test_gen_kind_n_hemjee(q):
    env = build_env(q)
    assert env.width == env.height == int(q.get("n", 10))
    assert env.start == (0, 0) and env.goal is not None
    assert any("S" in row for row in env.grid) and any("G" in row for row in env.grid)


@pytest.mark.parametrize("q", [
    {"source": "gen", "n": "4"},
    {"source": "gen", "n": "31"},
    {"source": "gen", "kind": "z"},
    {"source": "gen", "kind": "a", "width": "5"},
    {"source": "gen", "kind": "b", "corridor": "0"},
    {"source": "gen", "kind": "c", "density": "0.5"},
    {"source": "gen", "kind": "c", "mapseed": "-1"},
    {"source": "x"},
])
def test_gen_buruu_parametr_tatgalzana(q):
    with pytest.raises(BadRequest):
        build_env(q)


def test_goal_zuvuulne():
    env = build_env({"map": "m05_a", "goal": "2,0"})
    assert env.goal == (2, 0) and env.grid[4][4] == "."
    assert solve(env, 0.8, 0.95, 42)["astar"]["cost"] == 2


@pytest.mark.parametrize("goal", ["1,1", "0,0", "9,9", "-1,0", "abc", "2", "1,2,3", ""])
def test_goal_buruu_tatgalzana(goal):
    with pytest.raises(BadRequest):
        build_env({"map": "m05_a", "goal": goal})


def test_no_path_oroldlogo_algasna():
    ep = solve(*parse_params({"map": "no_path"}))["episode"]
    assert ep["skipped"] and ep["steps"] == 0 and len(ep["trail"]) == 1
    assert not solve(*parse_params({"map": "m05_a"}))["episode"]["skipped"]


def test_ijil_seed_ijil_ur_dun():
    q = parse_params({"map": "m10_c", "p": "0.7", "seed": "7"})
    assert solve(*q)["episode"] == solve(*q)["episode"]


def test_episodes_this_gants_zurag():
    out = episodes(*parse_episodes({"map": "m05_a", "episodes": "10"}))
    json.dumps(out)
    assert out["scope"] == "this" and len(out["summaries"]) == 1
    assert len(out["rows"]) == 10
    assert set(out["rows"][0]) == {"map", "success", "steps"}


def test_episodes_all_9_zurag():
    out = episodes(*parse_episodes({"scope": "all", "episodes": "10"}))
    json.dumps(out)
    assert out["scope"] == "all" and len(out["summaries"]) == 9
    assert len(out["rows"]) == 90


@pytest.mark.parametrize("q", [{"episodes": "9"}, {"episodes": "501"}, {"episodes": "abc"},
                               {"max_steps": "49"}, {"scope": "some"}])
def test_episodes_buruu_parametr(q):
    with pytest.raises(BadRequest):
        parse_episodes(q)


@pytest.fixture(scope="module")
def local_server():
    """scripts/serve_web.py-ийн handler-ийг санамсаргүй порт дээр асаана."""
    import importlib.util
    import threading
    from http.server import ThreadingHTTPServer
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "serve_web.py"
    spec = importlib.util.spec_from_file_location("serve_web", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    server = ThreadingHTTPServer(("127.0.0.1", 0), mod.LocalHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_http_api_json(local_server):
    from urllib.request import urlopen
    with urlopen(local_server + "/api/solve?map=m05_b&p=0.9", timeout=10) as r:
        assert r.status == 200
        assert r.headers["Content-Type"].startswith("application/json")
        assert "s-maxage" in r.headers["Cache-Control"]
        body = json.loads(r.read().decode("utf-8"))
    assert body["map"]["name"] == "m05_b" and body["vi"]["p"] == 0.9


def test_http_api_400(local_server):
    from urllib.error import HTTPError
    from urllib.request import urlopen
    with pytest.raises(HTTPError) as e:
        urlopen(local_server + "/api/solve?map=nope", timeout=10)
    assert e.value.code == 400
    assert "error" in json.loads(e.value.read().decode("utf-8"))


def test_http_episodes_json(local_server):
    from urllib.request import urlopen
    with urlopen(local_server + "/api/episodes?episodes=10", timeout=10) as r:
        assert r.status == 200
        assert r.headers["Content-Type"].startswith("application/json")
        assert "s-maxage" in r.headers["Cache-Control"]
        body = json.loads(r.read().decode("utf-8"))
    assert body["scope"] == "this" and len(body["rows"]) == 10


def test_http_episodes_400(local_server):
    from urllib.error import HTTPError
    from urllib.request import urlopen
    with pytest.raises(HTTPError) as e:
        urlopen(local_server + "/api/episodes?episodes=5", timeout=10)
    assert e.value.code == 400
    assert "error" in json.loads(e.value.read().decode("utf-8"))


def test_http_index(local_server):
    from urllib.request import urlopen
    with urlopen(local_server + "/", timeout=10) as r:
        assert r.status == 200 and b"/api/solve" in r.read()
