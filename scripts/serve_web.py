"""Вэб хувилбарыг Vercel-гүйгээр локалд ажиллуулна.

    python scripts/serve_web.py            # http://127.0.0.1:8000
    python scripts/serve_web.py --port 8600

public/ доторх статик файлыг өгч, /api/solve хүсэлтийг api/solve.py-ийн handler руу,
/api/episodes хүсэлтийг api/episodes.py-ийн handler руу дамжуулна.
"""
from __future__ import annotations

import argparse
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))

# Хоёулаа `handler` нэртэй тул өөр нэрээр импортлоно
from solve import handler as SolveHandler  # noqa: E402
from episodes import handler as EpisodesHandler  # noqa: E402

API_ROUTES = {"/api/solve": SolveHandler, "/api/episodes": EpisodesHandler}


class LocalHandler(SimpleHTTPRequestHandler):
    """Статик файл + /api/solve + /api/episodes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "public"), **kwargs)

    def end_headers(self) -> None:
        # Хөгжүүлэлтийн үед хөтөч хуучин index.html-ийг кэшээс харуулахгүй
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
    sys.stdout.reconfigure(encoding="utf-8")       # Windows консолд монгол үсэг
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
