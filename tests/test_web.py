"""Вэб API-ийн (warehouse/web.py) тест."""
import json

import pytest

from warehouse.web import ALL_MAPS, BadRequest, parse_params, solve


@pytest.mark.parametrize("name", ALL_MAPS)
def test_solve_json_bolno(name):
    out = solve(*parse_params({"map": name, "p": "0.8", "gamma": "0.95", "seed": "42"}))
    json.dumps(out)                                   # JSON болгож чадах ёстой
    m = out["map"]
    assert len(out["vi"]["V"]) == m["free_cells"]
    assert out["episode"]["trail"][0] == m["start"]
    if name == "no_path":
        assert out["astar"]["path"] is None and not out["episode"]["success"]
    else:
        assert out["astar"]["cost"] == out["bfs"]["cost"]


@pytest.mark.parametrize("q", [{"map": "nope"}, {"p": "0.5"}, {"gamma": "2"},
                               {"seed": "abc"}, {"seed": "-1"}])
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
])
def test_hil_utga_ba_default(q, expected):
    assert parse_params(q) == expected


def test_no_path_oroldlogo_algasna():
    ep = solve(*parse_params({"map": "no_path"}))["episode"]
    assert ep["skipped"] and ep["steps"] == 0 and len(ep["trail"]) == 1
    assert not solve(*parse_params({"map": "m05_a"}))["episode"]["skipped"]


def test_ijil_seed_ijil_ur_dun():
    q = parse_params({"map": "m10_c", "p": "0.7", "seed": "7"})
    assert solve(*q)["episode"] == solve(*q)["episode"]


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


def test_http_index(local_server):
    from urllib.request import urlopen
    with urlopen(local_server + "/", timeout=10) as r:
        assert r.status == 200 and b"/api/solve" in r.read()
