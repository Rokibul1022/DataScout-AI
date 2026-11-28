"""Start the local web app and open it in the browser.

    python run.py            # http://localhost:8000
    python run.py --port 8010 --no-browser

Works from any Python: if this interpreter is not the project's virtualenv,
the script starts itself again with .venv's Python.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def main() -> int:
    parser = argparse.ArgumentParser(description="Video Dataset Agent web app")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    in_venv = Path(sys.executable).resolve() == VENV_PYTHON.resolve()
    if not in_venv and VENV_PYTHON.is_file():
        return subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT)

    os.chdir(ROOT)
    try:
        from video_agent.webapp import serve
    except ImportError as exc:
        print(f"Could not import the app ({exc}).\nSet it up first:\n"
              "  py -3.10 -m venv .venv\n  .\\.venv\\Scripts\\python.exe -m pip install -e .")
        return 1
    try:
        server = serve(args.port)
    except OSError as exc:
        print(f"Could not start on port {args.port}: {exc}\nTry: python run.py --port 8010")
        return 1
    url = f"http://localhost:{args.port}"
    print(f"Video Dataset Agent is running at {url}\nPress Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
