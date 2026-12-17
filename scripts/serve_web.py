
from __future__ import annotations

import argparse
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))

from solve import handler as SolveHandler
from episodes import handler as EpisodesHandler

API_ROUTES = {"/api/solve": SolveHandler, "/api/episodes": EpisodesHandler}


class LocalHandler(SimpleHTTPRequestHandler):
    """Статик файл + /api/solve + /api/episodes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "public"), **kwargs)

    def end_headers(self) -> None:
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self) -> None:
        api = API_ROUTES.get(self.path.split("?", 1)[0])
        if api is not None:
            api.do_GET(self)
        else:
            super().do_GET()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Вэб хувилбарыг локалд ажиллуулах")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    server = ThreadingHTTPServer((args.host, args.port), LocalHandler)
    print(f"http://{args.host}:{args.port}  (Ctrl+C зогсоох)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
