"""
Start the app in the background, safe from the terminal it was started in.

    python start_app.py            start it (in its own hidden console) and open the browser
    python start_app.py --stop     stop it
    python start_app.py --status   is it running?
    python start_app.py --here     run it in this terminal instead (Ctrl+C stops it)

Why: on Windows every program attached to a terminal receives that terminal's stop signals
(Ctrl+C, Ctrl+Break, closing it). A server started with `streamlit run app.py` inside an editor's
terminal can be stopped by signals meant for something else. Started from here, the server has
a console of its own, and any stop signal it does receive is written to data/app.log with the
time, so an unexpected stop can be traced.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "data" / "app.log"            # starts, stops and stop signals, one line each
OUT = ROOT / "data" / "app.out.log"        # the server's own console output
PID = ROOT / "data" / "app.pid"
PORT = int(os.environ.get("APP_PORT", "8501"))
URL = f"http://localhost:{PORT}"
OPEN_BROWSER = True


def note(line: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {line}\n")


def serve() -> None:
    """Run Streamlit in this process, logging any stop signal before Streamlit acts on it."""
    original = signal.signal

    def logged(sig, handler):
        if callable(handler):
            def wrapped(signum, frame, _handler=handler):
                note(f"received {signal.Signals(signum).name}: the server is stopping")
                _handler(signum, frame)
            return original(sig, wrapped)
        return original(sig, handler)

    signal.signal = logged          # Streamlit installs its stop handlers through this
    note(f"server starting (pid {os.getpid()})")
    sys.argv = ["streamlit", "run", str(ROOT / "app.py"), "--server.port", str(PORT)]
    from streamlit.web.cli import main
    try:
        main()
    finally:
        note("server stopped")


def running() -> bool:
    try:
        return urllib.request.urlopen(f"{URL}/_stcore/health", timeout=2).read().strip() == b"ok"
    except OSError:
        return False


def start() -> int:
    if running():
        print(f"Already running at {URL}")
        if OPEN_BROWSER:
            webbrowser.open(URL)
        return 0
    LOG.parent.mkdir(parents=True, exist_ok=True)
    out = OUT.open("w", encoding="utf-8")       # a separate file: Windows would overwrite LOG through it
    flags = 0
    if sys.platform == "win32":     # its own hidden console and process group: no stray signals
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--serve"], cwd=ROOT,
                            stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            creationflags=flags, start_new_session=sys.platform != "win32")
    PID.write_text(str(proc.pid))
    print("Starting the app...", end="", flush=True)
    for _ in range(120):
        if running():
            print(f"\nRunning at {URL}  (log: data/app.log, stop with: python start_app.py --stop)")
            if OPEN_BROWSER:
                webbrowser.open(URL)
            return 0
        if proc.poll() is not None:
            print(f"\nThe app exited during start-up; see {OUT}")
            return 1
        time.sleep(1)
        print(".", end="", flush=True)
    print(f"\nStill not answering after 2 minutes; see {OUT}")
    return 1


def stop() -> int:
    if not PID.exists():
        print("Not started with start_app.py (no data/app.pid)." + (" Something is serving the app, though."
                                                                    if running() else ""))
        return 1
    pid = PID.read_text().strip()
    note(f"stop requested with --stop (pid {pid})")
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", pid, "/T", "/F"], capture_output=True)
    else:
        os.killpg(int(pid), signal.SIGTERM)
    PID.unlink(missing_ok=True)
    print("Stopped.")
    return 0


def main() -> int:
    global PORT, URL, OPEN_BROWSER
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stop", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--here", action="store_true", help="run in this terminal (Ctrl+C stops it)")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    ap.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    PORT, URL, OPEN_BROWSER = args.port, f"http://localhost:{args.port}", not args.no_browser
    os.environ["APP_PORT"] = str(PORT)      # the background server reads the port from here
    if args.serve or args.here:
        serve()
        return 0
    if args.stop:
        return stop()
    if args.status:
        print(f"Running at {URL}" if running() else "Not running.")
        return 0
    return start()


if __name__ == "__main__":
    sys.exit(main())
